// The launch of step 5 at orders 8 and 4. The kernels are in roots_vr8.metal of rootfinder16, ssq_vr8.metal of ssqmoments16 and
// uniform_vr8.metal, and in the files with a 4.
#import "patchgeom16/apple_metal/launch.h"

extern const char linepot8_metal_source[], linepot4_metal_source[];
int linepot16_gpu_build_ssq_weights_r64(int ikernel, const rrq16_metal_tables *t, int patches, const void *group,
                                        const void *frame, void *levels, void *roots, void *w1, void *w3);
int linepot16_gpu_line3weights_uniform_refinement_r64(const rrq16_metal_tables *t, const void *group, const void *frame,
                                                      const void *levels, void *w1, void *w3);

// 0, -3 where there is no code yet, or -4 without a GPU. patch is rrq_edge_r64's. levels(3,m), roots(3,3,m), the parameter next
// to the target and the root from there, w1(8,3,m) of 1/R, w1(4,3,m) at order 4, and
// line(3,8,3,m) of r/R^3, for the Laplace and Helmholtz DLPn. At order 4 see ssq_vr4.metal.
int linepot8_gpu_build_ssq_weights_r64(const int *power, const int *nv, const int *patches, const int64_t *m, const void *start,
                                       const void *tx, const void *group, const void *patch, void *levels, const int *ikernel,
                                       const rrq8_metal_tables *tables, void *roots, void *w1, void *line)
{
    if (*nv == NV16)
        return linepot16_gpu_build_ssq_weights_r64(*ikernel, (const void *)tables, *patches, group, patch, levels, roots, w1, line);
    const bool four = *nv == NV4;
    const char *source = four ? linepot4_metal_source : linepot8_metal_source;
    const int info = pg8_gpu_targets(source, four ? @"roots_ssq4" : @"roots_ssq8", *ikernel, tables, *nv, 1, NULL, 3, *m, patch, tx,
                                     start, group, 2, (const void *[]){roots, levels});
    return info ? info : pg8_gpu_targets(source, four ? @"weights4" : @"weights8", *ikernel, tables, *nv, 1, NULL, 3, *m, patch, tx,
                                         start, group, 4, (const void *[]){roots, levels, w1, line});
}

int linepot8_gpu_line3weights_uniform_refinement_r64(const int *nv, const int64_t *m, const void *start, const void *tx,
                                                     const void *group, const void *patch, const void *levels, void *w1,
                                                     void *line, const int *ikernel, const rrq8_metal_tables *tables)
{
    if (*nv == NV16)
        return linepot16_gpu_line3weights_uniform_refinement_r64((const void *)tables, group, patch, levels, w1, line);
    return pg8_gpu_targets(*nv == NV4 ? linepot4_metal_source : linepot8_metal_source, *nv == NV4 ? @"uniform4" : @"uniform8",
                           *ikernel, tables, *nv, 1, NULL, 3, *m, patch, tx, start, group, 3, (const void *[]){levels, w1, line});
}
