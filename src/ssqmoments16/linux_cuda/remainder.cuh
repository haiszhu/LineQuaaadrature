#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>

namespace ssq16 {
// Same signed, unscaled K_(2j+1) as rsqrt_pow_remainder_moments_r64.
// One lane owns one polished root. Its warp has already stored w1.
// The real exterior fallback keeps its direct weights and zero correction.
template<class T,int N,int Depth>
__device__ void remainder_moments(T a,T b,const T *gl,const T *w1,T *out,int &info)
{
    static_assert(Depth>0);
    T re[Depth]{},im[Depth]{};
    if (!info && b!=0) {
        const T x[2]={-T(1)-a,T(1)-a};
        const T r[2]={hypot(x[0],b),hypot(x[1],b)};
        T power[2]={T(1)/r[0],T(1)/r[1]};
        const T iq[2]={power[0]*power[0],power[1]*power[1]};
        T prev=0;
        #pragma unroll
        for (int j=1;j<=Depth;++j) {
            if (j>1) {
                power[0]*=iq[0];
                power[1]*=iq[1];
            }
            re[j-1]=(power[0]-power[1])/T(2*j-1);
            if (fabs(a)>1) {
                // Cancel the limiting primitive constants before subtraction.
                T tail[2];
                #pragma unroll
                for (int s=0;s<2;++s) {
                    const T v=b/(r[s]+fabs(x[s]));
                    T poly=1;
                    for (int l=j-1;l>0;--l)
                        poly=T(1)+poly*(v*v)*T(j-l)/T(j+l);
                    tail[s]=poly*v*power[s]/T(j);
                }
                prev=a>0 ? tail[1]-tail[0] : tail[0]-tail[1];
            } else {
                prev=((x[1]*power[1]-x[0]*power[0])+T(2*j-2)*prev/b)/b/T(2*j-1);
            }
            im[j-1]=prev;
        }
        #pragma unroll 4
        for (int k=0;k<N;++k) {
            const T d=gl[k]-a,inv=T(1)/sqrt(d*d+b*b);
            T weight=w1[k];
            #pragma unroll
            for (int j=0;j<Depth;++j) {
                weight*=inv*inv;
                re[j]-=(d*inv)*weight;
                im[j]-=(b*inv)*weight;
            }
        }
        #pragma unroll
        for (int j=0;j<Depth;++j)
            if (!isfinite(re[j]) || !isfinite(im[j])) info=3;
    }
    #pragma unroll
    for (int j=0;j<Depth;++j) {
        out[2*j]=info ? T(CUDART_NAN_F) : re[j];
        out[2*j+1]=info ? T(CUDART_NAN_F) : im[j];
    }
}
} // namespace ssq16
