// Step 5 at order 8, in FP64: the roots of the near targets and their weights on the three edges. An edge takes the plain rule or
// the singularity swap, so there is no refinement. The formulas are in line3_weights8.cuh.
#include "patchgeom16/linux_cuda/launch.cuh"
#include "line3_weights8.cuh"

namespace line8 {
namespace {
// A block takes the near targets of one patch, a thread one target.
__global__ void weights_kernel(const long long *start,const double *tx,const unsigned *group,const rrq8::Group *g,int power,
    Weights<double> *weights)
{
    const size_t p=blockIdx.x;
    const long long a=start[p],b=start[p+1];
    const auto& patch=g->source[p].patch;
    const auto& t=g->tables;
    for(long long j=rrq8::first_of(group,a,b,rrq8::near_class)+threadIdx.x;j<b;j+=blockDim.x) {
        double x[3];
        Weights<double> e;
        rrq8::to_local(patch.frame,tx+3*(a+rrq8::place_of(group[j])),x);
        ssq_weights(t.gl,t.wgl,t.swap,patch.frame.edge,patch.edge,x,power,e);
        weights[j]=e;
    }
}
}
}

// 0, -3 where there is no code yet, or -7. power is the highest one of 1/R in the kernel. edge has the patches, and tx, start and
// group are those of copy-in and step 2. The Fortran array rfc holds all of a target's weights.
extern "C" int linepot8_gpu_build_ssq_weights_r64(const int *power,const int *nv,const int *npatches,const int64_t *m,const long long *start,
    const double *tx,const unsigned *group,const rrq8::Group *edge,line8::Weights<double> *weights)
{
    if(*nv==RRQ16_NODES) return linepot16_gpu_build_ssq_weights_r64(weights);
    if(*nv!=RRQ8_NODES) return -3;
    if(!*m) return 0;
    line8::weights_kernel<<<*npatches,rrq8::threads>>>(start,tx,group,edge,*power,weights);
    return rrq8::started();
}

// The finer nodes of order 16. At order 8 there is nothing left to do: its edges take rfc 0 and 4 alone.
extern "C" int linepot8_gpu_line3weights_uniform_refinement_r64(const int *nv,const void *,const void *,const void *,const void *,const void *,
    const void *,void *weff1)
{
    return *nv==RRQ16_NODES ? linepot16_gpu_line3weights_uniform_refinement_r64(weff1):*nv==RRQ8_NODES ? 0:-3;
}
