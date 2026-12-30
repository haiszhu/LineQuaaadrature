// The launch of step 6 at orders 8 and 4. The kernel is in angle_vr8.metal.
#import "patchgeom16/apple_metal/launch.h"

extern const char solidangle8_metal_source[], solidangle4_metal_source[];
int solidangle16_gpu_evaluate_solid_angle_integral_fast_r64(const rrq16_metal_tables *t, int patches, const void *group,
                                                            const void *frame, const void *levels, void *omega, const void *self,
                                                            const void *roots);

// 0, -3 where there is no code yet, or -4 without a GPU. patch is rrq_edge_r64's, levels and roots step 5's. angle(m).
int solidangle8_gpu_evaluate_solid_angle_integral_fast_r64(const int *nv, const int *patches, const int64_t *m, const void *start,
                                                           const void *tx, const void *group, const void *patch,
                                                           const void *levels, void *angle, const int *ikernel,
                                                           const rrq8_metal_tables *tables, const void *self, const void *roots)
{
    if (*nv == NV16)
        return solidangle16_gpu_evaluate_solid_angle_integral_fast_r64((const void *)tables, *patches, group, patch, levels, angle,
                                                                       self, roots);
    return pg8_gpu_targets(*nv == NV4 ? solidangle4_metal_source : solidangle8_metal_source, *nv == NV4 ? @"angles4" : @"angles8",
                           *ikernel, tables, *nv, 1, NULL, 1, *m, patch, tx, start, group, 4, (const void *[]){self, roots, levels, angle});
}
