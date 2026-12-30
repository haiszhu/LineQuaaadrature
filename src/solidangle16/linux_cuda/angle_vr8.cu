// Step 6 at orders 8 and 4, at order 8 in FP64: the solid angle of each patch at its near targets, with 2 pi for those on the patch. A target on
// another piece of a cut patch, self but not in self_class, gets it only where the angle came out on the far side. The formulas are
// in asvestas_solid_angle8.cuh and asvestas_solid_angle4.cuh.
#include "patchgeom16/linux_cuda/launch.cuh"
#include "../../linepot16/linux_cuda/line3_weights8.cuh"
#include "asvestas_solid_angle4.cuh"

namespace sa8 {
namespace {
__device__ inline double patch_angle(const rrq8::Group *g,size_t p,const double *x,const line8::Weights<double>& e)
{
    const auto& patch=g->source[p].patch;
    const auto& t=g->tables;
    double angle;
    solid_angle(t.gl,t.wgl,patch.frame.edge,patch.frame.end,patch.axes,x,e.w1,e.swap,e.z,e.rfc,angle);
    return angle;
}
__device__ inline rrq4::real patch_angle(const rrq4::Group *g,size_t p,const double *x,const line4::Weights<rrq4::real>& e)
{
    const auto& f=g->source[p].frame;
    return sa4::solid_angle(g->tables.line,f.edge,f.vertex,f.orientation,x,e);
}
// A block takes the near targets of one patch, a thread one target.
template<class Group,class W,class T> __global__ void angle_kernel(const long long *start,const double *tx,const unsigned *group,const int *self,
    const Group *g,const W *weights,T *omega)
{
    const size_t p=blockIdx.x;
    const long long a=start[p],b=start[p+1];
    for(long long j=rrq8::first_of(group,a,b,rrq8::near_class)+threadIdx.x;j<b;j+=blockDim.x) {
        double x[3];
        const long long i=a+rrq8::place_of(group[j]);
        rrq8::to_local(g->frame(p),tx+3*i,x);
        const W e=weights[j];
        T angle=patch_angle(g,p,x,e);
        if(rrq8::class_of(group[j])==rrq8::self_class || (self[i] && angle<-T(pi))) angle+=T(2*pi);
        omega[j]=angle;
    }
}
}
}

// 0, -3 where there is no code yet, or -7. edge has the patches, and weights are those of step 5.
extern "C" int solidangle8_gpu_evaluate_solid_angle_integral_fast_r64(const int *nv,const int *npatches,const int64_t *m,const long long *start,
    const double *tx,const unsigned *group,const void *edge,const void *weights,double *omega,
    const int *ikernel,const void *tables,const int *self)
{
    (void)ikernel; (void)tables;
    if(*nv==RRQ16_NODES) return solidangle16_gpu_evaluate_solid_angle_integral_fast_r64(omega);
    if(*nv!=RRQ8_NODES && *nv!=RRQ4_NODES) return -3;
    if(!*m) return 0;
    if(*nv==RRQ8_NODES) sa8::angle_kernel<<<*npatches,rrq8::threads>>>(start,tx,group,self,static_cast<const rrq8::Group*>(edge),
        static_cast<const line8::Weights<double>*>(weights),omega);
    else sa8::angle_kernel<<<*npatches,rrq8::threads>>>(start,tx,group,self,static_cast<const rrq4::Group*>(edge),
        static_cast<const line4::Weights<rrq4::real>*>(weights),reinterpret_cast<rrq4::real*>(omega));
    return rrq8::started();
}
