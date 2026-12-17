#include "ssq16_cuda.h"
#include "remainder.cuh"
#include "patch_queue.cuh"
#include "float_pair.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>

namespace ssq32 {
constexpr int threads=192, scans=8;

template<int N,bool weights,bool fifth> struct Tile {
    float h[N][32], j[weights ? (fifth ? 4:2):N][32];
    float f[!weights && fifth ? N:1][32];
};

// Let r=|t-z| and define H=int P/r, J=int P/r^3, K=int (t-a)P/r^3.
// Multiplication by t maps J to a*J+K and K to a*K+H-b^2*J.
// Keep K as a separate integral to avoid subtracting two large J terms.
__device__ inline Pair tail5(Pair u,Pair s) {
    return (2*u+s)/(3*(u*u*u)*((u+s)*(u+s)));
}

template<int N,bool legendre,bool fifth>
__device__ int moments(float a,float b,Tile<N,legendre,fifth>& tile,int lane,bool weak) {
    if (!isfinite(a) || !isfinite(b)) return 1;
    b=fabsf(b);
    if (b==0 && fabsf(a)<=1) return 2;
    Pair d=prod(b,b), c=prod(a,a)+d;
    Pair l=sum(1,a), r=sum(1,-a);
    Pair u=root(l*l+d), v=root(r*r+d);
    Pair outer=sum(1,fabsf(a))+(a>=0 ? u:v);
    Pair gap=sum(1,-fabsf(a)), near_end=a>=0 ? v:u;
    Pair ratio=gap.h>0 ? (outer*(near_end+gap))/d : outer/(near_end-gap);
    if (!(ratio.h>=1 && ratio.h<0x1p126f)) return 3;
    Pair both=u+v, diff=Pair{-4*a,0}/both, uv=u*v;
    Pair h=logarithm(ratio);
    // At |a|=1 the product b^2 * u * v can underflow even for finite J_0.
    Pair j=weak ? Pair{} : fabsf(a)>1 ? Pair{4*a,0}/(uv*(l*v-r*u)) : ((l*v+r*u)/uv)/d;
    Pair k=weak ? Pair{} : diff/uv, hp{},jp{},d0{},d1{};
    Pair even=k, odd{};
    if constexpr (legendre) if (!weak) odd=Pair{-both.h,-both.l}/uv;
    // F_p = integral P_p / r^5, G_p = integral (t-a) P_p / r^5.
    // Keep G separate as with K. Its boundary term uses 1/(3 r^3).
    Pair f{},g{},fp{},gd0{},gd1{},ge{},go{};
    if constexpr (fifth) if (!weak) {
        Pair iu=Pair{1,0}/(u*u*u), iv=Pair{1,0}/(v*v*v);
        if (fabsf(a)>1)
            f=tail5(near_end,sum(fabsf(a),-1))-tail5(a>=0 ? u:v,sum(fabsf(a),1));
        else
            f=(l*iu+r*iv+2*j)/(3*d);
        ge=iu-iv; go=(-1.f)*(iu+iv);
        g=ge*reciprocal(3);
    }
    bool ok=true;
    #pragma unroll
    for (int p=0;p<N;++p) {
        tile.h[p][lane]=h.h;
        if constexpr (!legendre) tile.j[p][lane]=j.h;
        ok&=isfinite(h.h) && isfinite(j.h);
        if constexpr (fifth) if (!weak) {
            if constexpr (!legendre) tile.f[p][lane]=f.h;
            ok&=isfinite(f.h);
            Pair fn=a*f+g;
            if constexpr (legendre) {
                fn=((2*p+1)*fn-p*fp)*reciprocal(p+1);
                Pair dn=(2*p+1)*j+gd0;
                gd0=gd1; gd1=dn;
                g=(dn+(p%2 ? ge:go))*reciprocal(3);
            } else {
                g=a*g+(j-d*f);
            }
            fp=f; f=fn;
        }
        if (!legendre && p==N-1) break;
        Pair end=p%2 ? both:diff;
        Pair hn,jn=a*j+k;
        if constexpr (legendre) {
            // Integrate (r P_p)' and advance D_p=int P'_p/r.
            Pair rhs=end+(2*p+1)*(a*h)+(2*a)*d0-(Pair{1,0}+c)*d1;
            hn=((2*p+1)*rhs+(p*p)*hp)*reciprocal((p+1)*(p+1));
            Pair dn=(2*p+1)*h+d0;
            d0=d1; d1=dn;
            if (!weak) jn=((2*p+1)*jn-p*jp)*reciprocal(p+1);
            // Integration by parts gives K_p = D_p - [P_p/r] at the endpoints.
            if (!weak) k=dn+(p%2 ? even:odd);
        } else {
            hn=(end+(2*p+1)*(a*h)-p*(c*hp))*reciprocal(p+1);
            k=a*k+(h-d*j);
        }
        hp=h; h=hn;
        jp=j; j=jn;
    }
    if constexpr (legendre) {
        tile.j[0][lane]=j.h;
        tile.j[1][lane]=k.h;
        if constexpr (fifth) if (!weak) {
            tile.j[2][lane]=f.h;
            tile.j[3][lane]=g.h;
            ok&=isfinite(f.h) && isfinite(g.h);
        }
        ok&=isfinite(j.h) && isfinite(k.h);
    }
    return ok ? 0:3;
}

template<int N,bool fifth>
__device__ void project(const Tile<N,true,fifth>& tile,const int *index,int lane,size_t base,int start,int batch,
                        const float *z,const float *gl,const float *table,
                        float *out1,float *out3,float *out5,int *info,bool remainder) {
    // Four lanes per root. Each lane reuses H across two (GL16) or
    // three (GL24) pairs of nodes, with independent even and odd FMAs.
    constexpr int width=4, per=N/(2*width), stride=N/2+1;
    int i=lane%width;
    for (int j=0;j<batch;j+=32/width) {
        int row=j+lane/width;
        bool active=row<batch;
        size_t id=0;
        float a[per]{},b[per]{},c[per]{},d[per]{},e[per]{},f[per]{};
        bool overflow=false,weak=false;
        if (active) {
            id=base+index[start+row];
            float eh[per]{},oh[per]{};
            #pragma unroll
            for (int p=0;p<N;p+=2) {
                float h0=tile.h[p][row],h1=tile.h[p+1][row];
                #pragma unroll
                for (int t=0;t<per;++t) {
                    int node=i+t*width;
                    eh[t]=fmaf(table[p*stride+node],h0,eh[t]);
                    oh[t]=fmaf(table[(p+1)*stride+node],h1,oh[t]);
                }
            }
            float x=z[2*id], y=z[2*id+1];
            weak=remainder && y!=0;
            float jn=tile.j[0][row],kn=tile.j[1][row];
            #pragma unroll
            for (int t=0;t<per;++t) {
                int node=i+t*width;
                float dx=gl[node]-x, dy=gl[N-1-node]-x;
                float left=sqrtf(fmaf(dx,dx,y*y)), right=sqrtf(fmaf(dy,dy,y*y));
                // L_i(t) = P_N(t)/((t-t_i)*P'_N(t_i)). Integrate
                // (r(t)^2-r(t_i)^2)*L_i/r^3 to recover w3 from w1, J_N and K_N.
                // For even N the inverse derivative flips sign at the mirror.
                float inv=table[(N-1)*stride+node]*(float(N)/(2*N-1));
                a[t]=(eh[t]+oh[t])*left; c[t]=(eh[t]-oh[t])*right;
                if (weak) { overflow|=!isfinite(a[t])||!isfinite(c[t]); continue; }
                b[t]=fmaf(-inv,fmaf(dx,jn,kn),eh[t]+oh[t])*left;
                d[t]=fmaf( inv,fmaf(dy,jn,kn),eh[t]-oh[t])*right;
                if constexpr (fifth) {
                    // Apply the same cardinal-polynomial identity to w3.
                    float fn=tile.j[2][row],gn=tile.j[3][row];
                    e[t]=fmaf(-inv*fmaf(dx,fn,gn),left*left*left,b[t]);
                    f[t]=fmaf( inv*fmaf(dy,fn,gn),right*right*right,d[t]);
                    overflow|=!isfinite(e[t])||!isfinite(f[t]);
                }
                overflow|=!isfinite(a[t])||!isfinite(b[t])||!isfinite(c[t])||!isfinite(d[t]);
            }
        }
        unsigned mask=__ballot_sync(0xffffffff,overflow);
        constexpr unsigned group=(1u<<width)-1;
        if (active) {
            bool bad=mask & (group<<(lane/width*width));
            if (bad && i==0 && !info[id]) info[id]=3;
            #pragma unroll
            for (int t=0;t<per;++t) {
                int node=i+t*width;
                if (bad) a[t]=b[t]=c[t]=d[t]=CUDART_NAN_F;
                if constexpr (fifth) if (!weak) {
                    out5[id*N+node]=bad ? CUDART_NAN_F:e[t];
                    out5[id*N+N-1-node]=bad ? CUDART_NAN_F:f[t];
                }
                out1[id*N+node]=a[t];     if (!weak) out3[id*N+node]=b[t];
                out1[id*N+N-1-node]=c[t]; if (!weak) out3[id*N+N-1-node]=d[t];
            }
        }
    }
}

template<int N,bool weights,bool fifth>
__global__ void evaluate(const int *off,const int *level,const float *roots,const float *gl,
                         const float *leg,float *out1,float *out3,float *out5,int *info,float *correction) {
    constexpr int threads=(!weights && fifth) ? 128:ssq32::threads;
    __shared__ Tile<N,weights,fifth> scratch[threads/32];
    __shared__ float table[N*(N/2+1)];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    Tile<N,weights,fifth>& tile=scratch[warp];
    size_t first=3ull*off[blockIdx.x], end=3ull*off[blockIdx.x+1];
    if (first==end) return;
    if constexpr (weights) {
        // Match the Fortran leg(degree,node) table used for solid angles.
        for (int i=threadIdx.x;i<N*N/2;i+=threads)
            table[(i%N)*(N/2+1)+i/N]=leg[i];
        __syncthreads();
    }
    __shared__ ssq16::PatchQueue<threads,scans> queue;
    for (size_t base=first;base<end;base+=queue.capacity) {
        int count=queue.collect(base,end,level,info);
        for (int start=warp*32;start<count;start+=threads) {
            int batch=min(32,count-start);
            if (lane<batch) {
                size_t id=base+queue.index[start+lane];
                int status=moments<N,weights,fifth>(roots[2*id],roots[2*id+1],tile,lane,correction && roots[2*id+1]!=0);
                if (status) {
                    info[id]=status;
                    for (int k=0;k<N;++k) tile.h[k][lane]=CUDART_NAN_F;
                    if constexpr (fifth && !weights)
                        for (int k=0;k<N;++k) tile.f[k][lane]=CUDART_NAN_F;
                    for (int k=0;k<(weights ? (fifth ? 4:2):N);++k) tile.j[k][lane]=CUDART_NAN_F;
                }
            }
            __syncwarp();
            if constexpr (weights) {
                project(tile,queue.index,lane,base,start,batch,roots,gl,table,out1,out3,out5,info,correction!=nullptr);
            } else {
                for (int j=0;j<batch;++j) {
                    size_t id=base+queue.index[start+j];
                    if (lane<N) {
                        out1[id*N+lane]=tile.h[lane][j];
                        out3[id*N+lane]=tile.j[lane][j];
                        if constexpr (fifth) out5[id*N+lane]=tile.f[lane][j];
                    }
                }
            }
            __syncwarp();
            if constexpr (weights) {
                if (correction && lane<batch) {
                    const size_t id=base+queue.index[start+lane];
                    constexpr int depth=fifth ? 2:1;
                    ssq16::remainder_moments<float,N,depth>(roots[2*id],roots[2*id+1],
                        gl,out1+id*N,correction+2*depth*id,info[id]);
                }
            }
        }
        // Finish all reads before reusing the queue and its counter.
        __syncthreads();
    }
}

template<bool weights,bool fifth=false>
int launch(int patches,int n,const int *offsets,const int *levels,const void *roots,
           const float *gl,const float *leg,float *a,float *b,float *f,int *info,void *stream,float *correction=nullptr) {
    if (patches<0 || (n!=16 && n!=24)) return cudaErrorInvalidValue;
    if (!patches) return cudaSuccess;
    if (!offsets || !levels || !roots || !a || !b || (fifth && !f) || !info ||
        (weights && (!gl || !leg))) return cudaErrorInvalidValue;
    constexpr int threads=(!weights && fifth) ? 128:ssq32::threads;
    auto s=static_cast<cudaStream_t>(stream);
    auto z=static_cast<const float*>(roots);
    if (n==16)
        evaluate<16,weights,fifth><<<patches,threads,0,s>>>(offsets,levels,z,gl,leg,a,b,f,info,correction);
    else
        evaluate<24,weights,fifth><<<patches,threads,0,s>>>(offsets,levels,z,gl,leg,a,b,f,info,correction);
    return cudaGetLastError();
}
} // namespace ssq32

extern "C" int ssq16_cuda_moments_r32(int patches,int n,const int *offsets,const int *levels,
                                      const void *roots,float *i1,float *i3,int *info,void *stream) {
    return ssq32::launch<false>(patches,n,offsets,levels,roots,nullptr,nullptr,i1,i3,nullptr,info,stream);
}

extern "C" int ssq16_cuda_weights_r32(int patches,int n,const int *offsets,const int *levels,
                                      const void *roots,const float *gl,const float *leg,
                                      float *w1,float *w3,int *info,void *stream) {
    return ssq32::launch<true>(patches,n,offsets,levels,roots,gl,leg,w1,w3,nullptr,info,stream);
}

extern "C" int ssq16_cuda_moments5_r32(int patches,int n,const int *offsets,const int *levels,
                                      const void *roots,float *i1,float *i3,float *i5,int *info,void *stream) {
    return ssq32::launch<false,true>(patches,n,offsets,levels,roots,nullptr,nullptr,i1,i3,i5,info,stream);
}

extern "C" int ssq16_cuda_weights5_r32(int patches,int n,const int *offsets,const int *levels,
                                      const void *roots,const float *gl,const float *leg,
                                      float *w1,float *w3,float *w5,int *info,void *stream) {
    return ssq32::launch<true,true>(patches,n,offsets,levels,roots,gl,leg,w1,w3,w5,info,stream);
}

extern "C" int ssq16_cuda_remainder_r32(int patches,int n,const int *offsets,const int *levels,
        const void *roots,const float *gl,const float *leg,
        float *w1,float *w3,float *w5,float *correction,int *info,void *stream) {
    if (patches && !correction) return cudaErrorInvalidValue;
    auto run=w5 ? ssq32::launch<true,true> : ssq32::launch<true,false>;
    return run(patches,n,offsets,levels,roots,gl,leg,w1,w3,w5,info,stream,correction);
}
