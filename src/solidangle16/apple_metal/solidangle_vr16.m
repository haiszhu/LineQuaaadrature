// The launch of step 6 at order 16. The kernel is in angle.metal.
#import "patchgeom16/apple_metal/launch.h"
#import "sa16_metal.h"

// frame has the edges, and levels and roots are step 5's. omega(near), in two floats, is without the 2 pi of a target on the
// patch: near self of group says where it goes, for step 8, and for Helmholtz step 7.
int solidangle16_gpu_evaluate_solid_angle_integral_fast_r64(const rrq16_metal_tables *t, int patches, const void *group,
                                                            const void *frame, const void *levels, void *omega, const void *self,
                                                            const void *roots)
{
    static sa16_metal_kernels *sa;
    static dispatch_once_t once;
    if (!t) return -3;
    @autoreleasepool {
        id<MTLCommandBuffer> commands = pg_gpu_commands(@"angle16");
        if (!commands) return -4;
        dispatch_once(&once, ^{ if (sa16_metal_create(&sa, commands.device)) sa = NULL; });
        if (!sa) return -4;
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(frame), *b = pg_gpu_parts(group), *o = pg_gpu_parts(omega);
        const int near = ((const int *)b[@"offsets"].contents)[patches];
        o[@"omega"] = pg_gpu_new(2.*near);
        o[@"info"] = pg_gpu_new(near);
        const int info = sa16_metal_angle_r64(sa, patches, NG16, b[@"offsets"], b[@"near tx"], b[@"near low"], a[@"sxbd"],
                                              a[@"sxbd low"], a[@"dsxbd"], a[@"wparam"], a[@"ends"], a[@"ends low"], a[@"gauge"],
                                              t->gl, pg_gpu_parts(levels)[@"levels"], pg_gpu_parts(roots)[@"roots"], o[@"omega"],
                                              o[@"info"], commands);
        [commands commit];
        return info ? -7 : near ? pg16_gpu_self_r64(group, self, o[@"omega"], near) : 0;
    }
}
