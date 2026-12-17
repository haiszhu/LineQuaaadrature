#include "ssq16_cuda.h"
#include "remainder.cuh"
#include "patch_queue.cuh"
#include "compensated.cuh"
#include <cmath>
#include <math_constants.h>

namespace ssq16 {
// One queue per triangle. Use two warps to limit per-block storage.
constexpr int threads=64, scans=24;

template<int N,bool fifth> struct Extra {};
template<int N> struct Extra<N,true> { double i5[N][32]; };
template<int N,bool fifth> struct Tile : Extra<N,fifth> {
    double i1[N][32],i3[N][32];
};

// One independent polished root per lane. Both recurrences use the same
// endpoints. I3 at degree k uses I1 at degree k-2 before it is rounded.
// Integral from a positive endpoint distance s to infinity. Avoid
// subtracting nearly equal antiderivatives for roots outside [-1,1].
__device__ inline DD tail5(DD u,DD s) {
    return (2*u+s)/(3*(u*u*u)*((u+s)*(u+s)));
}

template<int N,bool fifth>
__device__ int moments(double a, double b, Tile<N,fifth>& tile, int lane,bool weak) {
    if (!isfinite(a) || !isfinite(b)) return 1;
    b=fabs(b);
    if (b==0 && fabs(a)<=1) return 2;
    DD d=prod(b,b), c=prod(a,a)+d;
    DD left=two_sum(1,a), right=two_sum(1,-a);
    DD u=root(left*left+d), v=root(right*right+d);
    DD outer=two_sum(1,fabs(a))+(a>=0 ? u:v);
    DD gap=two_sum(1,-fabs(a)), near_end=a>=0 ? v:u;
    // Rationalize near_end - gap for roots inside the interval.
    DD ratio=gap.h>0 ? (outer*(near_end+gap))/d : outer/(near_end-gap);
    if (!(ratio.h>=1 && ratio.h<0x1p1022)) return 3;
    DD sum=u+v, diff=DD{-4*a,0}/sum, uv=u*v;
    DD r=logarithm(ratio), s=diff+a*r;
    // The endpoint terms of I3 nearly cancel outside [-1,1].
    DD x=weak ? DD{} : fabs(a)>1 ? DD{4*a,0}/(uv*(left*v-right*u))
                   : (left*v+right*u)/(d*uv);
    DD y=weak ? DD{} : diff/uv+a*x;
    tile.i1[0][lane]=r.h;
    tile.i1[1][lane]=s.h;
    tile.i3[0][lane]=x.h;
    tile.i3[1][lane]=y.h;
    bool ok=isfinite(r.h) && isfinite(s.h) && isfinite(x.h) && isfinite(y.h);
    DD f{},g{};
    if constexpr (fifth) if (!weak) {
        DD iu=DD{1,0}/(u*u*u), iv=DD{1,0}/(v*v*v);
        if (fabs(a)>1)
            f=tail5(near_end,two_sum(fabs(a),-1))-tail5(a>=0 ? u:v,two_sum(fabs(a),1));
        else
            f=(left*iu+right*iv+2*x)/(3*d);
        g=(iu-iv)*reciprocal(3)+a*f;
        tile.i5[0][lane]=f.h;
        tile.i5[1][lane]=g.h;
        ok&=isfinite(f.h) && isfinite(g.h);
    }
    #pragma unroll 4
    for (int k=2;k<N;++k) {
        DD h=((k%2 ? diff:sum)+(2*k-1)*(a*s)-(k-1)*(c*r))*reciprocal(k);
        DD tile_prev=r; r=s; s=h;
        tile.i1[k][lane]=h.h;
        ok&=isfinite(h.h);
        if (weak) continue;
        DD j=tile_prev+(2*a)*y-c*x;
        tile.i3[k][lane]=j.h;
        ok&=isfinite(j.h);
        if constexpr (fifth) {
            DD next=x+(2*a)*g-c*f;
            tile.i5[k][lane]=next.h;
            ok&=isfinite(next.h);
            f=g; g=next;
        }
        x=y; y=j;
    }
    return ok ? 0:3;
}

// Two mirrored nodes share even high products and have opposite odd
// high products. The low words of the supplied table remain independent.
struct Dot {
    double total=0, corr=0;
    __device__ void add(double hi, double m) {
        DD p=prod(hi,m), s=two_sum(total,p.h);
        corr+=s.l+p.l;
        total=s.h;
    }
};
struct PairDot {
    Dot even,odd;
    double low=0,mirror=0;
    __device__ void add(bool odd_power,double h,double l,double r,double m) {
        (odd_power ? odd:even).add(h,m);
        low=__fma_rn(l,m,low);
        mirror=__fma_rn(r,m,mirror);
    }
    __device__ double value(bool reflect) const {
        DD s=two_sum(even.total,reflect ? -odd.total:odd.total);
        double err=even.corr+(reflect ? -odd.corr:odd.corr);
        return s.h+((s.l+err)+(reflect ? mirror:low));
    }
};

template<int N>
__device__ bool symmetric(const double *hi,int lane) {
    bool ok=true;
    for (int i=lane;i<N*N/2;i+=32) {
        int k=i/(N/2),j=i%(N/2);
        double h=hi[N*k+j];
        ok&=(hi[N*k+N-1-j]==(k%2 ? -h:h));
    }
    return __all_sync(0xffffffff,ok);
}

__device__ void rescale(double t,double x,double y,double& w1,double& w3) {
    double dx=t-x, dist=sqrt(dx*dx+y*y);
    w1*=dist;
    w3*=dist*dist*dist;
}

// Cooperating lanes must agree on overflow before writing either output.
template<int width>
__device__ bool failed(bool bad,int lane) {
    unsigned mask=__ballot_sync(0xffffffff,bad);
    constexpr unsigned group=0xffffffffu>>(32-width);
    return (mask & (group<<(lane/width*width)))!=0;
}

template<int N,bool fifth>
__device__ void transform(const Tile<N,fifth>& tile,const int *index,int lane,size_t base,int start,int batch,
                          const double *roots,const double *gl,const double *hi,const double *lo,
                          double *out1,double *out3,double *out5,int *info,bool paired,bool remainder) {
    if (paired && !fifth && !remainder) {
        // Four roots per warp for GL16, eight for GL24. A lane owns one
        // or three mirrored node pairs and reuses both moments across them.
        constexpr int per=N==16 ? 1:3;
        constexpr int width=N/(2*per);
        int i=lane%width;
        for (int j=0;j<batch;j+=32/width) {
            int row=j+lane/width;
            bool active=row<batch;
            size_t id=0;
            double a[per]{},b[per]{},c[per]{},d[per]{};
            bool overflow=false;
            if (active) {
                id=base+index[start+row];
                PairDot r[per],s[per];
                #pragma unroll 4
                for (int k=0;k<N;++k) {
                    double p=tile.i1[k][row], q=tile.i3[k][row];
                    #pragma unroll
                    for (int t=0;t<per;++t) {
                        int node=i+t*width;
                        double h=hi[N*k+node], l=lo[N*k+node], u=lo[N*k+N-1-node];
                        r[t].add(k%2,h,l,u,p);
                        s[t].add(k%2,h,l,u,q);
                    }
                }
                double x=roots[2*id], y=roots[2*id+1];
                #pragma unroll
                for (int t=0;t<per;++t) {
                    int node=i+t*width;
                    a[t]=r[t].value(false); b[t]=s[t].value(false);
                    c[t]=r[t].value(true);  d[t]=s[t].value(true);
                    rescale(gl[node],x,y,a[t],b[t]);
                    rescale(gl[N-1-node],x,y,c[t],d[t]);
                    overflow|=!isfinite(a[t])||!isfinite(b[t])||!isfinite(c[t])||!isfinite(d[t]);
                }
            }
            bool bad=failed<width>(overflow,lane);
            if (active) {
                if (bad && i==0 && !info[id]) info[id]=3;
                #pragma unroll
                for (int t=0;t<per;++t) {
                    int node=i+t*width;
                    if (bad) a[t]=b[t]=c[t]=d[t]=CUDART_NAN;
                    out1[id*N+node]=a[t];     out3[id*N+node]=b[t];
                    out1[id*N+N-1-node]=c[t]; out3[id*N+N-1-node]=d[t];
                }
            }
        }
        return;
    }
    // One row per lane for three outputs or a non-mirrored input table.
    for (int j=0;j<batch;++j) {
        size_t id=base+index[start+j];
        const bool weak=remainder && roots[2*id+1]!=0;
        double a=0,b=0,f=0;
        if (lane<N) {
            Dot r,s,v;
            #pragma unroll 4
            for (int k=0;k<N;++k) {
                double h=hi[k*N+lane],l=lo[k*N+lane];
                r.add(h,tile.i1[k][j]);
                if (!weak) s.add(h,tile.i3[k][j]);
                r.corr+=l*tile.i1[k][j];
                if (!weak) s.corr+=l*tile.i3[k][j];
                if constexpr (fifth) if (!weak) {
                    v.add(h,tile.i5[k][j]);
                    v.corr+=l*tile.i5[k][j];
                }
            }
            a=r.total+r.corr;
            b=s.total+s.corr;
            rescale(gl[lane],roots[2*id],roots[2*id+1],a,b);
            if constexpr (fifth) if (!weak) {
                double x=gl[lane]-roots[2*id], y=roots[2*id+1], dist=sqrt(x*x+y*y);
                f=(v.total+v.corr)*dist*dist*dist*dist*dist;
            }
        }
        if (failed<32>(!isfinite(a)||!isfinite(b)||!isfinite(f),lane)) {
            if (lane==0 && !info[id]) info[id]=3;
            a=b=f=CUDART_NAN;
        }
        if (lane<N) {
            out1[id*N+lane]=a;
            if (!weak) out3[id*N+lane]=b;
            if constexpr (fifth) if (!weak) out5[id*N+lane]=f;
        }
    }
}

template<int N,bool weights,bool fifth>
__global__ void evaluate(const int *offsets,const int *levels,const double *roots,
                         const double *gl,const double *hi,const double *lo,
                         double *out1,double *out3,double *out5,int *info,double *correction) {
    __shared__ Tile<N,fifth> scratch[threads/32];
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    Tile<N,fifth>& tile=scratch[warp];
    const size_t first=3ull*offsets[blockIdx.x], end=3ull*offsets[blockIdx.x+1];
    if (first==end) return;
    const bool paired=weights && !fifth && symmetric<N>(hi,lane);
    __shared__ PatchQueue<threads,scans> queue;
    for (size_t base=first;base<end;base+=queue.capacity) {
        int count=queue.collect(base,end,levels,info);
        for (int start=warp*32;start<count;start+=threads) {
            int batch=min(32,count-start);
            if (lane<batch) {
                size_t id=base+queue.index[start+lane];
                int status=moments(roots[2*id],roots[2*id+1],tile,lane,correction && roots[2*id+1]!=0);
                if (status) {
                    info[id]=status;
                    for (int k=0;k<N;++k) {
                        tile.i1[k][lane]=tile.i3[k][lane]=CUDART_NAN;
                        if constexpr (fifth) tile.i5[k][lane]=CUDART_NAN;
                    }
                }
            }
            __syncwarp();
            if constexpr (weights) {
                transform(tile,queue.index,lane,base,start,batch,roots,gl,hi,lo,out1,out3,out5,info,paired,correction!=nullptr);
            } else {
                for (int j=0;j<batch;++j) {
                    size_t id=base+queue.index[start+j];
                    if (lane<N) {
                        out1[id*N+lane]=tile.i1[lane][j];
                        out3[id*N+lane]=tile.i3[lane][j];
                        if constexpr (fifth) out5[id*N+lane]=tile.i5[lane][j];
                    }
                }
            }
            __syncwarp();
            if constexpr (weights) {
                if (correction && lane<batch) {
                    const size_t id=base+queue.index[start+lane];
                    constexpr int depth=fifth ? 2:1;
                    ssq16::remainder_moments<double,N,depth>(roots[2*id],roots[2*id+1],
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
           const double *gl,const double *hi,const double *lo,double *a,double *b,double *f,
           int *info,void *stream,double *correction=nullptr) {
    if (patches<0 || (n!=16 && n!=24)) return cudaErrorInvalidValue;
    if (!patches) return cudaSuccess;
    if (!offsets || !levels || !roots || !a || !b || (fifth && !f) || !info ||
        (weights && (!gl || !hi || !lo))) return cudaErrorInvalidValue;
    auto s=static_cast<cudaStream_t>(stream);
    auto z=static_cast<const double*>(roots);
    if (n==16)
        evaluate<16,weights,fifth><<<patches,threads,0,s>>>(offsets,levels,z,gl,hi,lo,a,b,f,info,correction);
    else
        evaluate<24,weights,fifth><<<patches,threads,0,s>>>(offsets,levels,z,gl,hi,lo,a,b,f,info,correction);
    return cudaGetLastError();
}
} // namespace ssq16

extern "C" int ssq16_cuda_moments_r64(int patches,int n,const int *offsets,const int *levels,
                                      const void *roots,double *i1,double *i3,int *info,void *stream) {
    return ssq16::launch<false>(patches,n,offsets,levels,roots,nullptr,nullptr,nullptr,i1,i3,nullptr,info,stream);
}

extern "C" int ssq16_cuda_weights_r64(int patches,int n,const int *offsets,const int *levels,
                                      const void *roots,const double *gl,const double *hi,const double *lo,
                                      double *w1,double *w3,int *info,void *stream) {
    return ssq16::launch<true>(patches,n,offsets,levels,roots,gl,hi,lo,w1,w3,nullptr,info,stream);
}

extern "C" int ssq16_cuda_moments5_r64(int patches,int n,const int *offsets,const int *levels,
                                      const void *roots,double *i1,double *i3,double *i5,int *info,void *stream) {
    return ssq16::launch<false,true>(patches,n,offsets,levels,roots,nullptr,nullptr,nullptr,i1,i3,i5,info,stream);
}

extern "C" int ssq16_cuda_weights5_r64(int patches,int n,const int *offsets,const int *levels,
                                      const void *roots,const double *gl,const double *hi,const double *lo,
                                      double *w1,double *w3,double *w5,int *info,void *stream) {
    return ssq16::launch<true,true>(patches,n,offsets,levels,roots,gl,hi,lo,w1,w3,w5,info,stream);
}

extern "C" int ssq16_cuda_remainder_r64(int patches,int n,const int *offsets,const int *levels,
        const void *roots,const double *gl,const double *hi,const double *lo,
        double *w1,double *w3,double *w5,double *correction,int *info,void *stream) {
    if (patches && !correction) return cudaErrorInvalidValue;
    auto run=w5 ? ssq16::launch<true,true> : ssq16::launch<true,false>;
    return run(patches,n,offsets,levels,roots,gl,hi,lo,w1,w3,w5,info,stream,correction);
}
