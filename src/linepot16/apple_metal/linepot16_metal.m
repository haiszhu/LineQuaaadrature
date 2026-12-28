// Host side of the float-pair and FP32 Metal line weights, after
// src/linux_cuda/uniform.cu and uniform_fp32.cu.
#import "linepot16_metal.h"

// Threads in a threadgroup (a multiple of 32) and targets per pass over the
// four level queues, which hold 24 bytes a target in threadgroup memory.
#ifndef LINEPOT16_METAL_UNIFORM
#define LINEPOT16_METAL_UNIFORM 128, 512
#endif
// The same for the FP32 kernels.
#ifndef LINEPOT16_METAL_UNIFORM_R32
#define LINEPOT16_METAL_UNIFORM_R32 128, 512
#endif

extern const char linepot16_metal_source[], linepot16_metal_source_r32[];

@interface Linepot16MetalKernels : NSObject {
@public
    // [precision][fifth][order]: float pairs then FP32, 1/R^5 or not, 16 then 24
    id<MTLComputePipelineState> uniform[2][2][2];
}
@end
@implementation Linepot16MetalKernels
@end

int linepot16_metal_create(linepot16_metal_kernels **kernels, id<MTLDevice> device)
{
    static const int layouts[2][2] = {{LINEPOT16_METAL_UNIFORM}, {LINEPOT16_METAL_UNIFORM_R32}};
    if (!kernels) return 1;
    *kernels = NULL;
    if (!device) return 1;
    Linepot16MetalKernels *k = [Linepot16MetalKernels new];
    const char *source[] = {linepot16_metal_source, linepot16_metal_source_r32};
    NSString *name[] = {@"uniform16", @"uniform24", @"uniform16_5", @"uniform24_5"};
    // The float-pair library, then the FP32 one, with the same kernel names.
    for (int precision = 0; precision < 2; ++precision) {
        const int *layout = layouts[precision];
        // 32 KiB of threadgroup memory: the queues, four counters and the flags.
        if (layout[0] < 32 || layout[0] % 32 || layout[1] < 1 || 24 * layout[1] + 16 + layout[0] / 8 > 32768)
            return 2;
        MTLCompileOptions *options = [MTLCompileOptions new];
        // Every operation is rounded as written.
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        options.preprocessorMacros = @{@"THREADS": @(layout[0]), @"BATCH": @(layout[1])};
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source[precision]) options:options error:&error];
        if (!library) {
            NSLog(@"linepot16 Metal kernels: %@", error.localizedDescription);
            return 2;
        }
        for (int i = 0; i < 4; ++i) {
            id<MTLComputePipelineState> pipeline =
                [device newComputePipelineStateWithFunction:[library newFunctionWithName:name[i]] error:&error];
            // Eight lanes of one 32-lane SIMD group share a job.
            if (!pipeline || (int)pipeline.maxTotalThreadsPerThreadgroup < layout[0] ||
                pipeline.threadExecutionWidth != 32) {
                NSLog(@"linepot16 Metal %@: %@", name[i],
                      error ? error.localizedDescription : @"unsupported threadgroup or SIMD group size");
                return 2;
            }
            k->uniform[precision][i / 2][i % 2] = pipeline;
        }
    }
    *kernels = (linepot16_metal_kernels *)(__bridge_retained void *)k;
    return 0;
}

int linepot16_metal_destroy(linepot16_metal_kernels *kernels)
{
    if (kernels) (void)(__bridge_transfer Linepot16MetalKernels *)(void *)kernels;
    return 0;
}

// One compute pass for either precision: scalar is the size of a value, two
// floats or one, and w5 is nil without the fifth power.
static int uniform(const linepot16_metal_kernels *kernels, int precision, int patches, int order,
                   id<MTLBuffer> offsets, id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> wparam,
                   id<MTLBuffer> p, id<MTLBuffer> levels, id<MTLBuffer> w1, id<MTLBuffer> w3, id<MTLBuffer> w5,
                   bool fifth, id<MTLCommandBuffer> commands)
{
    static const int layouts[2][2] = {{LINEPOT16_METAL_UNIFORM}, {LINEPOT16_METAL_UNIFORM_R32}};
    if (patches == 0 && (order == 16 || order == 24)) return 0;
    if (order == 8 || order == 4) return 3;
    const size_t q = 29 * (size_t)order, scalar = (precision ? 1 : 2) * sizeof(float);
    if (!kernels || patches < 0 || (order != 16 && order != 24) || !commands || !offsets || !tx || !sxbd ||
        !wparam || !p || !levels || !w1 || !w3 || w1 == w3 || (fifth && (!w5 || w5 == w1 || w5 == w3)) ||
        offsets.length < ((size_t)patches + 1) * sizeof(int) || sxbd.length < (size_t)patches * 9 * q * scalar ||
        wparam.length < q * scalar || p.length < q * order * scalar)
        return 1;
    // The pair count bounds the remaining arrays. Shared storage lets the
    // host read it; a private buffer is taken on trust.
    if (offsets.storageMode == MTLStorageModeShared) {
        const int *o = offsets.contents;
        if (o[0] != 0) return 1;
        for (int b = 0; b < patches; ++b)
            if (o[b + 1] < o[b]) return 1;
        const size_t pairs = (size_t)o[patches], weights = pairs * 3 * order * scalar;
        if (tx.length < pairs * 3 * scalar || levels.length < pairs * 3 * sizeof(int) || w1.length < weights ||
            w3.length < weights || (fifth && w5.length < weights))
            return 1;
    }
    Linepot16MetalKernels *k = (__bridge Linepot16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:k->uniform[precision][fifth][order == 24]];
    id<MTLBuffer> buffers[] = {offsets, tx, sxbd, wparam, p, levels, w1, w3, w5};
    for (int i = 0; i < (fifth ? 9 : 8); ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    [pass dispatchThreadgroups:MTLSizeMake(patches, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(layouts[precision][0], 1, 1)];
    [pass endEncoding];
    return 0;
}

int linepot16_metal_uniform_r64(const linepot16_metal_kernels *kernels, int patches, int order,
                                id<MTLBuffer> offsets, id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> wparam,
                                id<MTLBuffer> p, id<MTLBuffer> levels, id<MTLBuffer> w1, id<MTLBuffer> w3,
                                id<MTLCommandBuffer> commands)
{
    return uniform(kernels, 0, patches, order, offsets, tx, sxbd, wparam, p, levels, w1, w3, nil, false, commands);
}

int linepot16_metal_uniform_r32(const linepot16_metal_kernels *kernels, int patches, int order,
                                id<MTLBuffer> offsets, id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> wparam,
                                id<MTLBuffer> pt, id<MTLBuffer> levels, id<MTLBuffer> w1, id<MTLBuffer> w3,
                                id<MTLCommandBuffer> commands)
{
    return uniform(kernels, 1, patches, order, offsets, tx, sxbd, wparam, pt, levels, w1, w3, nil, false, commands);
}

int linepot16_metal_uniform5_r64(const linepot16_metal_kernels *kernels, int patches, int order,
                                 id<MTLBuffer> offsets, id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> wparam,
                                 id<MTLBuffer> p, id<MTLBuffer> levels, id<MTLBuffer> w1, id<MTLBuffer> w3,
                                 id<MTLBuffer> w5, id<MTLCommandBuffer> commands)
{
    return uniform(kernels, 0, patches, order, offsets, tx, sxbd, wparam, p, levels, w1, w3, w5, true, commands);
}

int linepot16_metal_uniform5_r32(const linepot16_metal_kernels *kernels, int patches, int order,
                                 id<MTLBuffer> offsets, id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> wparam,
                                 id<MTLBuffer> pt, id<MTLBuffer> levels, id<MTLBuffer> w1, id<MTLBuffer> w3,
                                 id<MTLBuffer> w5, id<MTLCommandBuffer> commands)
{
    return uniform(kernels, 1, patches, order, offsets, tx, sxbd, wparam, pt, levels, w1, w3, w5, true, commands);
}
