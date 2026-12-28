// Host side of the Metal solid angles, in float pairs and in FP32, after
// src/linux_cuda/angle.cu.
#import "sa16_metal.h"
#include <math.h>

// Threads in a threadgroup, a multiple of 32, and targets per pass over the
// queues, which hold 29 bytes a target in threadgroup memory.
#ifndef SA16_METAL_ANGLE
#define SA16_METAL_ANGLE 192, 512
#endif
// The same for the FP32 kernels, whose queues hold 15 bytes a target.
#ifndef SA16_METAL_ANGLE_R32
#define SA16_METAL_ANGLE_R32 128, 512
#endif

extern const char sa16_metal_source[], sa16_metal_source_r32[];

@interface Sa16MetalKernels : NSObject {
@public
    id<MTLComputePipelineState> angles16, angles24, angles16_r32, angles24_r32;
}
@end
@implementation Sa16MetalKernels
@end

int sa16_metal_create(sa16_metal_kernels **kernels, id<MTLDevice> device)
{
    static const int layouts[2][2] = {{SA16_METAL_ANGLE}, {SA16_METAL_ANGLE_R32}};
    if (!kernels) return 1;
    *kernels = NULL;
    if (!device) return 1;
    Sa16MetalKernels *k = [Sa16MetalKernels new];
    const char *source[] = {sa16_metal_source, sa16_metal_source_r32};
    id<MTLComputePipelineState> __strong *state[] = {&k->angles16, &k->angles24, &k->angles16_r32, &k->angles24_r32};
    NSString *name[] = {@"angles16", @"angles24"};
    // The float-pair library, then the FP32 one, with the same kernel names.
    for (int precision = 0; precision < 2; ++precision) {
        const int *layout = layouts[precision], batch = layout[1], scratch = batch > 16 * 24 ? batch : 16 * 24;
        // 32 KiB of threadgroup memory at order 24. In pairs: the edges in
        // the frame, the shares or gauge vectors, and the sums, status,
        // queues and counters. In FP32: the gauge vectors, sums, status,
        // queues and counters.
        const int bytes = precision ? 4 * 3 * 29 * 24 + 4 * batch + batch + 2 * 5 * batch + 4 * 5
                                    : 4 * 3 * (19 * 24 + 12) + 4 * 6 * scratch + 8 * batch + batch + 2 * 3 * batch +
                                          2 * 4 * batch + 4 * 6;
        if (layout[0] < 32 || layout[0] % 32 || batch < 1 || batch > 65535 || bytes > 32768) return 2;
        MTLCompileOptions *options = [MTLCompileOptions new];
        // The float pairs and triples need every operation rounded as written.
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        options.preprocessorMacros = @{@"THREADS": @(layout[0]), @"BATCH": @(batch)};
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source[precision]) options:options error:&error];
        if (!library) {
            NSLog(@"solidangle16 Metal kernels: %@", error.localizedDescription);
            return 2;
        }
        for (int i = 0; i < 2; ++i) {
            id<MTLComputePipelineState> pipeline =
                [device newComputePipelineStateWithFunction:[library newFunctionWithName:name[i]] error:&error];
            // Eight lanes of a 32-wide SIMD group share a pair or a tile.
            if (!pipeline || (int)pipeline.maxTotalThreadsPerThreadgroup < layout[0] ||
                pipeline.threadExecutionWidth != 32) {
                NSLog(@"solidangle16 Metal %@: %@", name[i],
                      error ? error.localizedDescription : @"unsupported threadgroup size or SIMD width");
                return 2;
            }
            *state[2 * precision + i] = pipeline;
        }
    }
    *kernels = (sa16_metal_kernels *)(__bridge_retained void *)k;
    return 0;
}

int sa16_metal_destroy(sa16_metal_kernels *kernels)
{
    if (kernels) (void)(__bridge_transfer Sa16MetalKernels *)(void *)kernels;
    return 0;
}

// hi + lo in three floats.
static void split(double hi, double lo, float *f)
{
    f[0] = (float)hi;
    const double r = (hi - f[0]) + lo;
    f[1] = (float)r;
    f[2] = (float)(r - f[1]);
}

// For the first half of the nodes, in two doubles, high then low: the exact
// Gauss node x_j beside gl[j], its weight w_j, and leg(j,k) = (k + 1/2) w_j
// P_k(x_j), row k of the inverse of the matrix P_k(x_j). At an FP64 node P_n
// is of the size of a rounding error, so Bonnet's recurrence runs in two
// doubles. Returns nonzero when gl[j] is not a Gauss node to FP64.
#pragma STDC FP_CONTRACT OFF
static int rule(int n, const double *gl, double *x, double *w, double *leg)
{
    for (int j = 0; j < n / 2; ++j) {
        double ph[26], pl[26], xh = gl[j], xl = 0;
        for (int pass = 0; pass < 2; ++pass) {
            ph[0] = 1;
            pl[0] = 0;
            ph[1] = xh;
            pl[1] = xl;
            for (int k = 1; k < n; ++k) {
                const double c = 2 * k + 1, th = xh * ph[k], tl = fma(xh, ph[k], -th) + (xh * pl[k] + xl * ph[k]);
                const double uh = c * th, ul = fma(c, th, -uh) + c * tl;
                const double vh = k * ph[k - 1], vl = fma(k, ph[k - 1], -vh) + k * pl[k - 1];
                const double sh = uh - vh, e = sh - uh, sl = ((uh - (sh - e)) - (vh + e)) + (ul - vl);
                const double rh = sh / (k + 1), rl = (fma(-rh, k + 1, sh) + sl) / (k + 1);
                ph[k + 1] = rh + rl;
                pl[k + 1] = rl - (ph[k + 1] - rh);
            }
            if (pass == 0) {
                // One Newton step with P_n' = n (x P_n - P_{n-1})/(x^2 - 1).
                xl = -(ph[n] + pl[n]) * (xh * xh - 1) / (n * (xh * ph[n] - ph[n - 1]));
                if (!(fabs(xl) < 1e-14)) return 1;
            }
        }
        // w = 2 (1 - x^2)/(n P_{n-1})^2
        const double qh = xh * xh, ql = fma(xh, xh, -qh) + 2 * xh * xl;
        const double sh = 1 - qh, e = sh - 1, sl = ((1 - (sh - e)) - (qh + e)) - ql;
        const double p = ph[n - 1], dh = p * p, dl = fma(p, p, -dh) + 2 * p * pl[n - 1], n2 = (double)n * n;
        const double mh = n2 * dh, ml = fma(n2, dh, -mh) + n2 * dl;
        const double q1 = sh / mh, q2 = ((fma(-q1, mh, sh) + sl) - q1 * ml) / mh, wh = 2 * q1, wl = 2 * q2;
        x[2 * j] = xh;
        x[2 * j + 1] = xl;
        w[2 * j] = wh;
        w[2 * j + 1] = wl;
        for (int k = 0; k < n; ++k) {
            const double th = wh * ph[k], tl = fma(wh, ph[k], -th) + (wh * pl[k] + wl * ph[k]);
            const double f = k + 0.5, uh = f * th, ul = fma(f, th, -uh) + f * tl;
            leg[2 * (j + (n / 2) * k)] = uh;
            leg[2 * (j + (n / 2) * k) + 1] = ul;
        }
    }
    return 0;
}

int sa16_metal_angle_r64(const sa16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                         id<MTLBuffer> tx, id<MTLBuffer> tx_low, id<MTLBuffer> sxbd, id<MTLBuffer> sxbd_low,
                         id<MTLBuffer> deriv, id<MTLBuffer> weights, id<MTLBuffer> ends, id<MTLBuffer> ends_low,
                         id<MTLBuffer> gauge, const double *gl, id<MTLBuffer> levels, id<MTLBuffer> roots,
                         id<MTLBuffer> ias, id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    static const int layout[] = {SA16_METAL_ANGLE};
    if (patches == 0 && (order == 16 || order == 24)) return 0;
    if (order == 8 || order == 4) return 3;
    const size_t one = sizeof(float), pair = 2 * one, p = (size_t)patches, n = (size_t)order, q = 29 * n;
    if (!kernels || patches < 0 || (order != 16 && order != 24) || !commands || !offsets || !tx || !tx_low || !sxbd ||
        !sxbd_low || !deriv || !weights || !ends || !ends_low || !gauge || !gl || !levels || !roots || !ias || !info ||
        ias == info || offsets.length < (p + 1) * sizeof(int) || sxbd.length < p * 9 * q * pair ||
        sxbd_low.length < p * 9 * q * one || deriv.length < p * 9 * q * pair || weights.length < q * pair ||
        ends.length < p * 18 * pair || ends_low.length < p * 18 * one || gauge.length < p * 3 * pair)
        return 1;
    const int half = order / 2;
    double x[24], w[24], leg[2 * 12 * 24];
    for (int j = 0; j < order; ++j)
        if (!isfinite(gl[j]) || gl[j] != -gl[order - 1 - j] || (j && gl[j] <= gl[j - 1]) || fabs(gl[j]) >= 1) return 1;
    if (rule(order, gl, x, w, leg)) return 1;
    // The target count bounds the remaining arrays. Shared storage lets the
    // host read it; a private buffer is taken on trust.
    if (offsets.storageMode == MTLStorageModeShared) {
        const int *o = offsets.contents;
        if (o[0] != 0) return 1;
        for (int b = 0; b < patches; ++b)
            if (o[b + 1] < o[b]) return 1;
        const size_t m = (size_t)o[patches];
        if (tx.length < m * 3 * pair || tx_low.length < m * 3 * one || levels.length < m * 3 * sizeof(int) ||
            roots.length < m * 3 * 2 * pair || ias.length < m * pair || info.length < m * sizeof(int))
            return 1;
    }
    // The kernel's Table: the exact nodes, the Legendre transform at the first
    // half of them, (2k+1)/(k+1) and k/(k+1), 1/(k+1)^2, 1/(2k+1) and the
    // weights, each in three floats.
    id<MTLBuffer> table = [commands.device newBufferWithLength:(3 * n + 3 * half * n + 6 * (n + 1) + 3 * n + 30 + 3 * n) *
                                                               one
                                                       options:MTLResourceStorageModeShared];
    if (!table) return 2;
    float *t = table.contents, *transform = t + 3 * n, *alpha = transform + 3 * half * n, *beta = alpha + 3 * (n + 1);
    float *square = beta + 3 * (n + 1), *odd = square + 3 * n, *wgl = odd + 30;
    for (int j = 0; j < half; ++j) {
        split(x[2 * j], x[2 * j + 1], t + 3 * j);
        split(-x[2 * j], -x[2 * j + 1], t + 3 * (order - 1 - j));
        split(w[2 * j], w[2 * j + 1], wgl + 3 * j);
        split(w[2 * j], w[2 * j + 1], wgl + 3 * (order - 1 - j));
        for (int k = 0; k < order; ++k)
            split(leg[2 * (j + half * k)], leg[2 * (j + half * k) + 1], transform + 3 * (j + half * k));
    }
    for (int k = 0; k <= order + 9; ++k) {
        // a/b in two doubles.
        const double num[] = {2 * k + 1, k, 1, 1}, den[] = {k + 1, k + 1, (double)(k + 1) * (k + 1), 2 * k + 1};
        float *out[] = {k <= order ? alpha + 3 * k : NULL, k <= order ? beta + 3 * k : NULL,
                        k < order ? square + 3 * k : NULL, k < 10 ? odd + 3 * k : NULL};
        for (int i = 0; i < 4; ++i) {
            const double quotient = num[i] / den[i];
            if (out[i]) split(quotient, fma(-quotient, den[i], num[i]) / den[i], out[i]);
        }
    }
    Sa16MetalKernels *k = (__bridge Sa16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:order == 16 ? k->angles16 : k->angles24];
    id<MTLBuffer> buffers[] = {offsets, tx, tx_low, sxbd, sxbd_low, deriv, weights, ends,
                               ends_low, gauge, table, levels, roots, ias, info};
    for (int i = 0; i < 15; ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    [pass dispatchThreadgroups:MTLSizeMake(patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    [pass endEncoding];
    return 0;
}

int sa16_metal_angle_r32(const sa16_metal_kernels *kernels, int patches, int order, id<MTLBuffer> offsets,
                         id<MTLBuffer> tx, id<MTLBuffer> sxbd, id<MTLBuffer> deriv, id<MTLBuffer> weights,
                         id<MTLBuffer> ends, id<MTLBuffer> gauge, id<MTLBuffer> gl, id<MTLBuffer> wgl,
                         id<MTLBuffer> leg, id<MTLBuffer> levels, id<MTLBuffer> roots, id<MTLBuffer> ias,
                         id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    static const int layout[] = {SA16_METAL_ANGLE_R32};
    if (patches == 0 && (order == 16 || order == 24)) return 0;
    if (order == 8 || order == 4) return 3;
    const size_t one = sizeof(float), p = (size_t)patches, n = (size_t)order, q = 29 * n;
    if (!kernels || patches < 0 || (order != 16 && order != 24) || !commands || !offsets || !tx || !sxbd || !deriv ||
        !weights || !ends || !gauge || !gl || !wgl || !leg || !levels || !roots || !ias || !info || ias == info ||
        offsets.length < (p + 1) * sizeof(int) || sxbd.length < p * 9 * q * one || deriv.length < p * 9 * q * one ||
        weights.length < q * one || ends.length < p * 18 * one || gauge.length < p * 3 * one || gl.length < n * one ||
        wgl.length < n * one || leg.length < n * n * one)
        return 1;
    // The target count bounds the remaining arrays. Shared storage lets the
    // host read it; a private buffer is taken on trust.
    if (offsets.storageMode == MTLStorageModeShared) {
        const int *o = offsets.contents;
        if (o[0] != 0) return 1;
        for (int b = 0; b < patches; ++b)
            if (o[b + 1] < o[b]) return 1;
        const size_t m = (size_t)o[patches];
        if (tx.length < m * 3 * one || levels.length < m * 3 * sizeof(int) || roots.length < m * 3 * 2 * one ||
            ias.length < m * one || info.length < m * sizeof(int))
            return 1;
    }
    Sa16MetalKernels *k = (__bridge Sa16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:order == 16 ? k->angles16_r32 : k->angles24_r32];
    id<MTLBuffer> buffers[] = {offsets, tx, sxbd, deriv, weights, ends, gauge, gl, wgl, leg, levels, roots, ias, info};
    for (int i = 0; i < 14; ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    [pass dispatchThreadgroups:MTLSizeMake(patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    [pass endEncoding];
    return 0;
}
