// Step 5 at order 16, in FP64: the roots of the close targets, and their weights on the three edges. rfc 0 to 3 is the plain rule at
// 1, 4, 8 or 16 times the nodes, 4 the singularity swap. The kernels are those of rootfinder16, ssqmoments16 and uniform.cu.
#include "patchgeom16/linux_cuda/launch16.h"
#include "../../rootfinder16/linux_cuda/rf16_cuda.h"
#include "../../ssqmoments16/linux_cuda/ssq16_cuda.h"
#include "linepot16_cuda.h"

using rrq16::reserve;
using rrq16::ng;

namespace {
bool fifth(int kernel) { return kernel==RRQ8_LAP_DLPN || kernel==RRQ8_HELM_DLPN || kernel==RRQ8_STO_DLPN; }   // 1/R^5 too
}

// Both return 0 or -7.
extern "C" {
// The roots, and the weights of the edges with a swap. correction is what is left of 1/R^3 and 1/R^5, for step 7.
int linepot16_gpu_build_ssq_weights_r64(void *batch)
{
    auto& g=*static_cast<rrq16::Batch*>(batch);
    if(!g.close) return 0;
    const size_t C=g.close;
    const bool five=fifth(g.kernel);
    if(!reserve(g.roots,6*C) || !reserve(g.rfc,3*C) || !reserve(g.codes,4*C) || !reserve(g.w1,3*ng*C) || !reserve(g.w3,3*ng*C) ||
       (five && !reserve(g.w5,3*ng*C)) || !reserve(g.correction,(five ? 12:6)*C)) return -7;
    // A root that was not found has rfc 3, which needs none.
    if(rf16_cuda_roots_ssq_r64(g.patches,ng,g.close_start,g.close_tx,g.gl,g.root_sx,g.coeff,g.roots,g.codes,g.rfc,nullptr,nullptr,nullptr,nullptr) ||
       ssq16_cuda_remainder_r64(g.patches,ng,g.close_start,g.rfc,g.roots,g.gl,g.hi,g.lo,g.w1,g.w3,g.w5,g.correction,g.codes,nullptr)) return -7;
    return rrq16::started();
}

// The weights of the other edges.
int linepot16_gpu_line3weights_uniform_refinement_r64(void *batch)
{
    auto& g=*static_cast<rrq16::Batch*>(batch);
    if(!g.close) return 0;
    const int error=fifth(g.kernel) ?
        linepot16_cuda_uniform5_r64(g.patches,ng,g.close_start,g.close_tx,g.sxbd,g.wparam,g.refine,g.rfc,g.w1,g.w3,g.w5,nullptr) :
        linepot16_cuda_uniform_r64(g.patches,ng,g.close_start,g.close_tx,g.sxbd,g.wparam,g.refine,g.rfc,g.w1,g.w3,nullptr);
    return error ? -7:rrq16::started();
}
}
