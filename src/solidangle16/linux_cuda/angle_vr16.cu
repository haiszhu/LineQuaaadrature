// Step 6 at order 16, in FP64: the solid angle of each patch at its close targets. angle.cu has the kernel. Step 8 adds the 2 pi of the
// targets on the patch.
#include "patchgeom16/linux_cuda/launch16.h"
#include "sa16_cuda.h"

namespace {
// A target on another piece of a cut patch gets the 2 pi too where the angle came out on the far side.
__global__ void pieces(int close,const int *close_ids,const int *pself,const double *omega,int *self)
{
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<close && pself[close_ids[k]] && omega[k]<-3.141592653589793) self[k]=1;
}
}

// 0 or -7.
extern "C" int solidangle16_gpu_evaluate_solid_angle_integral_fast_r64(void *batch)
{
    auto& g=*static_cast<rrq16::Batch*>(batch);
    if(!g.close) return 0;
    if(!rrq16::reserve(g.omega,g.close)) return -7;
    cudaMemsetAsync(g.omega,0,size_t(g.close)*sizeof(double),0);
    if(sa16_cuda_angle_r64(g.patches,rrq16::ng,g.close_start,g.close_tx,g.sxbd,g.dsxbd,g.wparam,g.ends,g.gauge,g.gl,g.wgl,g.leg,g.hi,g.lo,
           g.rfc,g.roots,g.omega,g.codes+3*size_t(g.close),nullptr)) return -7;
    pieces<<<(g.close+127)/128,128>>>(g.close,g.close_ids,g.pself,g.omega,g.self);
    return rrq16::started();
}
