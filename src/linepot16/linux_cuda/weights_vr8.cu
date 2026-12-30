// Step 5 at orders 8 and 4: the roots of the near targets and their weights on the three edges, at order 8 in FP64. There an edge takes
// the plain rule or the singularity swap, and at order 4 the root finds the finer nodes too, so there is no refinement. The formulas are
// in line3_weights8.cuh and line3_weights4.cuh.
#include "patchgeom16/linux_cuda/launch.cuh"
#include "line3_weights8.cuh"

namespace line8 {
namespace {
__device__ inline void target_weights(const rrq8::Group *g,size_t p,const double *x,int power,Weights<double>& e)
{
    const auto& patch=g->source[p].patch;
    const auto& t=g->tables;
    ssq_weights(t.gl,t.wgl,t.swap,patch.frame.edge,patch.edge,x,power,e);
}
__device__ inline void target_weights(const rrq4::Group *g,size_t p,const double *x,int power,line4::Weights<rrq4::real>& e)
{
    const auto& f=g->source[p].frame;
    line4::ssq_weights(g->tables.line,f.edge,f.orientation,x,power,e);
}
// A block takes the near targets of one patch, a thread one target.
template<class Group,class W> __global__ void weights_kernel(const long long *start,const double *tx,const unsigned *group,const Group *g,int power,
    W *weights)
{
    const size_t p=blockIdx.x;
    const long long a=start[p],b=start[p+1];
    for(long long j=rrq8::first_of(group,a,b,rrq8::near_class)+threadIdx.x;j<b;j+=blockDim.x) {
        double x[3];
        W e;
        rrq8::to_local(g->frame(p),tx+3*(a+rrq8::place_of(group[j])),x);
        target_weights(g,p,x,power,e);
        weights[j]=e;
    }
}
}
}

// 0, -3 where there is no code yet, or -7. power is the highest one of 1/R in the kernel. edge has the patches, and tx, start and
// group are those of copy-in and step 2. The Fortran array rfc holds all of a target's weights.
extern "C" int linepot8_gpu_build_ssq_weights_r64(const int *power,const int *nv,const int *npatches,const int64_t *m,const long long *start,
    const double *tx,const unsigned *group,const void *edge,void *weights)
{
    if(*nv==RRQ16_NODES) return linepot16_gpu_build_ssq_weights_r64(weights);
    if(*nv!=RRQ8_NODES && *nv!=RRQ4_NODES) return -3;
    if(!*m) return 0;
    if(*nv==RRQ8_NODES) line8::weights_kernel<<<*npatches,rrq8::threads>>>(start,tx,group,static_cast<const rrq8::Group*>(edge),*power,
        static_cast<line8::Weights<double>*>(weights));
    else line8::weights_kernel<<<*npatches,rrq8::threads>>>(start,tx,group,static_cast<const rrq4::Group*>(edge),*power,
        static_cast<line4::Weights<rrq4::real>*>(weights));
    return rrq8::started();
}

// The finer nodes of order 16. At orders 8 and 4 there is nothing left to do.
extern "C" int linepot8_gpu_line3weights_uniform_refinement_r64(const int *nv,const void *,const void *,const void *,const void *,const void *,
    const void *,void *weff1)
{
    return *nv==RRQ16_NODES ? linepot16_gpu_line3weights_uniform_refinement_r64(weff1):*nv==RRQ8_NODES || *nv==RRQ4_NODES ? 0:-3;
}
