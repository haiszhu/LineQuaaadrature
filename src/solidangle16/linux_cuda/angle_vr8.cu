// Step 6 at order 8, in FP64: the solid angle of each patch at its near targets, with 2 pi for those on the patch. A target on
// another piece of a cut patch, self but not in self_class, gets it only where the angle came out on the far side. The formulas are
// in asvestas_solid_angle8.cuh.
#include "patchgeom16/linux_cuda/launch.cuh"
#include "../../linepot16/linux_cuda/line3_weights8.cuh"

namespace sa8 {
namespace {
// A block takes the near targets of one patch, a thread one target.
__global__ void angle_kernel(const long long *start,const double *tx,const unsigned *group,const int *self,const rrq8::Group *g,
    const line8::Weights<double> *weights,double *omega)
{
    const size_t p=blockIdx.x;
    const long long a=start[p],b=start[p+1];
    const auto& patch=g->source[p].patch;
    const auto& f=patch.frame;
    const auto& t=g->tables;
    for(long long j=rrq8::first_of(group,a,b,rrq8::near_class)+threadIdx.x;j<b;j+=blockDim.x) {
        double x[3],angle;
        const long long i=a+rrq8::place_of(group[j]);
        rrq8::to_local(f,tx+3*i,x);
        const line8::Weights<double> e=weights[j];
        solid_angle(t.gl,t.wgl,f.edge,f.end,patch.axes,x,e.w1,e.swap,e.z,e.rfc,angle);
        if(rrq8::class_of(group[j])==rrq8::self_class || (self[i] && angle<-pi)) angle+=2*pi;
        omega[j]=angle;
    }
}
}
}

// 0, -3 where there is no code yet, or -7. edge has the patches, and weights are those of step 5.
extern "C" int solidangle8_gpu_evaluate_solid_angle_integral_fast_r64(const int *nv,const int *npatches,const int64_t *m,const long long *start,
    const double *tx,const unsigned *group,const rrq8::Group *edge,const line8::Weights<double> *weights,double *omega,
    const int *ikernel,const void *tables,const int *self)
{
    (void)ikernel; (void)tables;
    if(*nv==RRQ16_NODES) return solidangle16_gpu_evaluate_solid_angle_integral_fast_r64(omega);
    if(*nv!=RRQ8_NODES) return -3;
    if(!*m) return 0;
    sa8::angle_kernel<<<*npatches,rrq8::threads>>>(start,tx,group,self,edge,weights,omega);
    return rrq8::started();
}
