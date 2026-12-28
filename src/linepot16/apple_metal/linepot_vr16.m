// The launches of step 5 at order 16, and the singularity swaps of step 7. The kernels are those of rootfinder16, ssqmoments16,
// uniform.metal and swap_vr16.metal.
#import "patchgeom16/apple_metal/launch.h"
#include "patchgeom16/apple_metal/pack.h"
#import "../../rootfinder16/apple_metal/rf16_metal.h"
#import "../../ssqmoments16/apple_metal/ssq16_metal.h"
#import "linepot16_metal.h"
#include <string.h>

extern const char linepot16_swap_source[];

// For step 7 of the DLPn. levels gets swap(3,near), a number for each edge with a singularity swap and a root off the edge, else
// -1, and for each number cubic(3,16), the node's vector, and jacobian(9*16+12). The host waits to count them, as on CUDA.
int linepot16_gpu_project_swaps_r64(const rrq16_metal_tables *t, int patches, const void *group, const void *frame,
                                    const void *levels, const void *z, const void *w1, const void *w3)
{
    NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(frame), *b = pg_gpu_parts(group), *l = pg_gpu_parts(levels);
    id<MTLBuffer> roots = pg_gpu_parts(z)[@"roots"];
    const size_t edges = 3*(size_t)((const int *)b[@"offsets"].contents)[patches];
    struct constants constants;
    int count = 0;
    if (pg_gpu_wait()) return -7;
    l[@"swap"] = pg_gpu_new(edges);
    const int *level = l[@"levels"].contents;
    const float *root = roots.contents;
    int *slot = l[@"swap"].contents;
    for (size_t i = 0; slot && i < edges; ++i) slot[i] = level[i] == 4 && root[4*i + 2] != 0 ? count++ : -1;
    l[@"cubic"] = pg_gpu_new(6.*NG16*count);
    l[@"jacobian"] = pg_gpu_new(2.*(9*NG16 + 12)*count);
    if (!slot || !l[@"cubic"] || !l[@"jacobian"]) return -7;
    if (!count) return 0;
    memset(&constants, 0, sizeof constants);
    pack_constants(t->gl, t->wgl, NG16, &constants);
    id<MTLComputeCommandEncoder> pass = pg_gpu_start(linepot16_swap_source, @"project_swaps16", 0);
    if (!pass) return -4;
    BIND(pass, b[@"offsets"], l[@"swap"], roots, pg_gpu_parts(w1)[@"w"], pg_gpu_parts(w3)[@"w"], l[@"w5"], a[@"local deriv"],
         a[@"deriv"], a[@"deriv low"], a[@"frame"], a[@"root line"], a[@"root sx"], a[@"root sx low"], a[@"coeff"], a[@"coeff low"],
         b[@"near tx"], b[@"near low"], l[@"cubic"], l[@"jacobian"]);
    [pass setBytes:&constants length:sizeof constants atIndex:19];
    [pass dispatchThreadgroups:MTLSizeMake(patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    pg_gpu_end(pass);
    return 0;
}

// frame has the edges, of rrq_edge_r64. levels(3,near), roots(2,3,near), and w1, w3 and for the DLPn w5(16,3,near), two floats
// each, of the targets near and on a patch, as group lists them. levels has w5.
int linepot16_gpu_build_ssq_weights_r64(int ikernel, const rrq16_metal_tables *t, int patches, const void *group,
                                        const void *frame, void *levels, void *roots, void *w1, void *w3)
{
    static rf16_metal_kernels *rf;
    static ssq16_metal_kernels *ssq;
    static dispatch_once_t once;
    if (!t) return -3;
    @autoreleasepool {
        id<MTLCommandBuffer> commands = pg_gpu_commands(@"roots16");
        if (!commands) return -4;
        dispatch_once(&once, ^{
            if (rf16_metal_create(&rf, commands.device) || ssq16_metal_create(&ssq, commands.device)) rf = NULL;
        });
        if (!rf) return -4;
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(frame), *b = pg_gpu_parts(group),
            *l = pg_gpu_parts(levels), *z = pg_gpu_parts(roots);
        const double near = ((const int *)b[@"offsets"].contents)[patches];
        id<MTLBuffer> offsets = b[@"offsets"];
        l[@"levels"] = pg_gpu_new(3*near);
        l[@"steps"] = pg_gpu_new(3*near);
        l[@"info"] = pg_gpu_new(3*near);
        z[@"roots"] = pg_gpu_new(12*near);
        pg_gpu_parts(w1)[@"w"] = pg_gpu_new(6*NG16*near);
        pg_gpu_parts(w3)[@"w"] = pg_gpu_new(6*NG16*near);
        int info = rf16_metal_roots_ssq_r64(rf, patches, NG16, offsets, b[@"near tx"], b[@"near low"], t->gl, a[@"root sx"],
                                            a[@"root sx low"], a[@"coeff"], a[@"coeff low"], z[@"roots"], l[@"steps"],
                                            l[@"levels"], nil, nil, nil, commands);
        if (ikernel == 4 || ikernel == 9 || ikernel == 13) {
            l[@"w5"] = pg_gpu_new(6*NG16*near);
            info = info || ssq16_metal_weights5_r64(ssq, patches, NG16, offsets, l[@"levels"], z[@"roots"], t->gl, t->leg,
                                                    pg_gpu_parts(w1)[@"w"], pg_gpu_parts(w3)[@"w"], l[@"w5"], l[@"info"], commands);
        } else
            info = info || ssq16_metal_weights_r64(ssq, patches, NG16, offsets, l[@"levels"], z[@"roots"], t->gl, t->leg,
                                                   pg_gpu_parts(w1)[@"w"], pg_gpu_parts(w3)[@"w"], l[@"info"], commands);
        [commands commit];
        return info ? -7 : 0;
    }
}

int linepot16_gpu_line3weights_uniform_refinement_r64(const rrq16_metal_tables *t, const void *group, const void *frame,
                                                      const void *levels, void *w1, void *w3)
{
    static linepot16_metal_kernels *line;
    static dispatch_once_t once;
    @autoreleasepool {
        id<MTLCommandBuffer> commands = pg_gpu_commands(@"uniform16");
        if (!commands) return -4;
        dispatch_once(&once, ^{ if (linepot16_metal_create(&line, commands.device)) line = NULL; });
        if (!line) return -4;
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(frame), *b = pg_gpu_parts(group), *l = pg_gpu_parts(levels);
        const int patches = (int)(b[@"mid counts"].length/16);
        id<MTLBuffer> refine = pg_gpu_new(2*NQ16*NG16), offsets = b[@"offsets"], w = pg_gpu_parts(w1)[@"w"], v = pg_gpu_parts(w3)[@"w"];
        if (!refine) return -7;
        pack(t->refine, NQ16*NG16, NULL, 2, refine.contents, NULL);
        const int info = l[@"w5"] ? linepot16_metal_uniform5_r64(line, patches, NG16, offsets, b[@"near tx"], a[@"sxbd"],
                                                               a[@"wparam"], refine, l[@"levels"], w, v, l[@"w5"], commands)
                                  : linepot16_metal_uniform_r64(line, patches, NG16, offsets, b[@"near tx"], a[@"sxbd"],
                                                              a[@"wparam"], refine, l[@"levels"], w, v, commands);
        [commands commit];
        return info ? -7 : 0;
    }
}
