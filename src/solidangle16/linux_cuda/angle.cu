#include "sa16_cuda.h"
#include "moments.cuh"

namespace sa16 {
template<class T> struct Point {
    T x,y,z;
    friend __device__ Point operator-(Point a,Point b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
    friend __device__ Point operator*(T k,Point a) { return {k*a.x,k*a.y,k*a.z}; }
    friend __device__ T dot(Point a,Point b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
    friend __device__ Point cross(Point a,Point b) {
        return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
    }
};

constexpr int threads=128;
template<class T> struct Angle {
    using V=Point<T>;
    using Z=Complex<T>;

    struct Frame {
        V q,u,v;
        __device__ void init(V gauge) {
            q=gauge;
            T x=fabs(q.x),y=fabs(q.y),z=fabs(q.z);
            V e=x<=y && x<=z ? V{1,0,0} : y<=z ? V{0,1,0} : V{0,0,1};
            u=e-dot(e,q)*q;
            u=(T(1)/sqrt(dot(u,u)))*u;
            v=cross(q,u);
        }
        __device__ Z project(V d) const { return {dot(u,d),dot(v,d)}; }
    };
    struct Rule {
        const T *weights,*gl,*wgl,*leg;
    };
    struct Edge {
        const V *x,*dx,*ends;
    };

    static __device__ T newton_tolerance(T imag) {
        // At unit scale FP32 steps can oscillate by a few ulps.
        if constexpr (std::is_same_v<T,float>) return 4.8e-7f;
        else return fmax(1.e-8*fabs(imag),1.e-15);
    }

    template<int N>
    static __device__ bool project(const Rule &r,const Frame &frame,const Edge &edge,V target,Z &root) {
        Z c[N],dc[N];
        // Subtract the target before the transform to retain the low bits
        // of the projected root near the edge.
        if constexpr (std::is_same_v<T,double>) {
            // Pair mirrored nodes and reuse the two projected coordinates
            // across eight coefficients. Even and odd rows differ in sign.
            constexpr int P=8;
            #pragma unroll 1
            for (int k=0;k<N;k+=P) {
                Z sum[P]={};
                #pragma unroll 4
                for (int i=0;i<N/2;++i) {
                    Z a=frame.project(edge.x[i]-target);
                    Z b=frame.project(edge.x[N-1-i]-target);
                    Z even=a+b,odd=a-b;
                    #pragma unroll
                    for (int j=0;j<P;++j)
                        sum[j]=sum[j]+r.leg[i*N+k+j]*(j%2 ? odd : even);
                }
                #pragma unroll
                for (int j=0;j<P;++j) c[k+j]=sum[j];
            }
        } else {
            // The smaller tile and late projection are faster in FP32.
            constexpr int P=4;
            #pragma unroll 1
            for (int k=0;k<N;k+=P) {
                V sum[P]={};
                #pragma unroll 4
                for (int i=0;i<N;++i) {
                    V d=edge.x[i]-target;
                    #pragma unroll
                    for (int j=0;j<P;++j) {
                        V term=r.leg[i*N+k+j]*d;
                        sum[j].x+=term.x; sum[j].y+=term.y; sum[j].z+=term.z;
                    }
                }
                #pragma unroll
                for (int j=0;j<P;++j) c[k+j]=frame.project(sum[j]);
            }
        }
        Z odd{},even{};
        #pragma unroll
        for (int k=N-1;k>=0;--k) {
            dc[k]=(2*k+T(1))*(k%2?even:odd);
            if (k%2) odd=odd+c[k];
            else even=even+c[k];
        }
        for (int it=0;it<20;++it) {
            Z last{1,0},cur=root;
            Z val=c[0]+c[1]*root, slope=dc[0]+dc[1]*root;
            // Fold the recurrence coefficients in double precision.
            // Full unrolling in single precision costs more registers.
            constexpr int unroll_factor=std::is_same_v<T,double> ? N : 1;
            #pragma unroll unroll_factor
            for (int k=2;k<N;++k) {
                Z next=((T(2)*k-1)/k)*root*cur-((k-T(1))/k)*last;
                val=val+c[k]*next;
                slope=slope+dc[k]*next;
                last=cur;
                cur=next;
            }
            Z step=val/slope;
            root=root-step;
            if (!isfinite(root.x) || !isfinite(root.y)) return false;
            T tol=newton_tolerance(root.y);
            if (norm2(step)<=tol*tol) return true;
        }
        return false;
    }

    template<int N>
    static __device__ int ssq(const Rule &r,const Frame &frame,const Edge &edge,V target,Z z,T &value) {
        Z w=z;
        if (!isfinite(z.x) || !isfinite(z.y) || !project<N>(r,frame,edge,target,w)) return 1;
        T i1[N],i12[N];
        if (!Moments<T>::template moments<N>(z,w,r.gl,r.wgl,i1,i12)) return 2;
        // P_j(-t)=(-1)^j P_j(t). Each row serves both mirrored nodes
        // and both moment families. Split odd and even parts in registers.
        T smooth=0,first=0,dual=0;
        #pragma unroll 1
        for (int k=0;k<N/2;++k) {
            T ae=0,ao=0,be=0,bo=0;
            #pragma unroll 2
            for (int t=0;t<N;t+=2) {
                T even=r.leg[k*N+t],odd=r.leg[k*N+t+1];
                ae+=even*i1[t]; ao+=odd*i1[t+1];
                be+=even*i12[t]; bo+=odd*i12[t+1];
            }
            #pragma unroll
            for (int side=0;side<2;++side) {
                int idx=side ? N-1-k : k;
                T a=side ? ae-ao : ae+ao;
                T b=side ? be-bo : be+bo;
                V d=edge.x[idx]-target;
                Z y=frame.project(d), dy=frame.project(edge.dx[idx]);
                T node=r.gl[idx];
                Z pole=Z{node,0}-w;
                T hh=(dy.y*y.x-dy.x*y.y)/norm2(y)-w.y/norm2(pole);
                T d1=sqrt(norm2(Z{node-z.x,z.y}));
                T factor=d1*dot(frame.q,d)*rsqrt(dot(d,d));
                smooth+=r.wgl[idx]*hh;
                first+=a*factor*hh;
                dual+=b*factor;
            }
        }
        Z product=frame.project(edge.ends[1]-target)*conj(frame.project(edge.ends[0]-target));
        T ang=atan2(product.y,product.x);
        T est=atan2(-w.y,-1-w.x)-atan2(-w.y,1-w.x)-smooth;
        constexpr T turn=T(6.2831853071795864769);
        T phase=-ang-turn*round((-est-ang)/turn);
        value+=phase-first-w.y*dual;
        return isfinite(value)?0:3;
    }

    template<int N>
    static __device__ void evaluate(const int *off,const V *tx,const V *sx,const V *ds,const V *ends,
                           const V *q,Rule rule,const int *levels,const Z *roots,T *ias,int *info) {
        // Compact the work for each edge within this block. Only targets
        // change order. Each target still receives its three edges in order.
        constexpr int batch=416;
        __shared__ unsigned short ids[batch];
        __shared__ int begin[5];
        __shared__ int counts[5], error[batch];
        __shared__ T sums[batch];
        __shared__ V wc[29*N];
        constexpr int slots=(batch+threads-1)/threads;
        const int tid=threadIdx.x;
        const size_t p=blockIdx.x;
        if (off[p]==off[p+1]) return;
        Frame frame;
        frame.init(q[p]);
        for (size_t first=off[p]; first<off[p+1]; first+=batch) {
            int m=min(batch,int(off[p+1]-first));
            for (int j=tid; j<m; j+=blockDim.x) {
                sums[j]=ias[first+j];
                error[j]=0;
            }
            for (int e=0;e<3;++e) {
                size_t index=3*p+e, start=index*29*N;
                Edge edge{sx+start,ds+start,ends+2*index};
                if (tid<5) counts[tid]=0;
                __syncthreads();
                // One compact list shared by the five levels.
                int lvl[slots],pos[slots];
                #pragma unroll
                for (int t=0;t<slots;++t) {
                    int j=tid+t*threads;
                    int l=(j<m && !error[j]) ? levels[3*(first+j)+e] : -1;
                    lvl[t]=l;
                    pos[t]=(unsigned(l)<=4)?atomicAdd(counts+l,1):0;
                }
                __syncthreads();
                if (tid<5) {
                    int offset=0;
                    for (int t=0;t<tid;++t) offset+=counts[t];
                    begin[tid]=offset;
                }
                __syncthreads();
                #pragma unroll
                for (int t=0;t<slots;++t) if (unsigned(lvl[t])<=4)
                    ids[begin[lvl[t]]+pos[t]]=tid+t*threads;
                for (int k=tid; k<29*N; k+=blockDim.x)
                    wc[k]=rule.weights[k]*cross(frame.q,edge.dx[k]);
                __syncthreads();
                for (int level=0;level<4;++level) {
                    int lo=(level==0 ? 0 : level==1 ? 1 : level==2 ? 5 : 13)*N;
                    int count=(level==0?1:2<<level)*N;
                    // Each eight-lane group streams consecutive nodes and
                    // reuses a weighted edge vector across several targets.
                    constexpr int lanes=8, width=std::is_same_v<T,float> ? 4 : 2;
                    unsigned mask=((1u<<lanes)-1)<<(tid%32/lanes*lanes);
                    const unsigned short *list=ids+begin[level];
                    int lane=tid%lanes;
                    for (int k=(tid/lanes)*width; k<counts[level]; k+=(blockDim.x/lanes)*width) {
                        V targets[width];
                        T sum[width]={};
                        #pragma unroll
                        for (int t=0;t<width;++t)
                            targets[t]=tx[first+list[k+t<counts[level] ? k+t : k]];
                        #pragma unroll 2
                        for (int i=lo+lane;i<lo+count;i+=lanes) {
                            V pt=edge.x[i],weight=wc[i];
                            #pragma unroll
                            for (int t=0;t<width;++t) {
                                V d=pt-targets[t];
                                T inv=rsqrt(dot(d,d));
                                T num=dot(d,weight)*(inv*inv), den=1-inv*dot(frame.q,d);
                                if constexpr (std::is_same_v<T,float>) sum[t]+=__fdividef(num,den);
                                else sum[t]+=num*__drcp_rn(den);
                            }
                        }
                        #pragma unroll
                        for (int sh=lanes/2;sh>0;sh>>=1) {
                            #pragma unroll
                            for (int t=0;t<width;++t) sum[t]+=__shfl_xor_sync(mask,sum[t],sh,lanes);
                        }
                        #pragma unroll
                        for (int t=0;t<width;++t)
                            if (lane==t && k+t<counts[level]) sums[list[k+t]]+=sum[t];
                    }
                }
                for (int k=tid; k<counts[4]; k+=blockDim.x) {
                    int j=ids[begin[4]+k];
                    T value=sums[j];
                    error[j]=ssq<N>(rule,frame,edge,tx[first+j],roots[3*(first+j)+e],value);
                    sums[j]=value;
                }
                __syncthreads();
            }
            for (int j=tid; j<m; j+=blockDim.x) {
                int code=error[j];
                if (!code && !isfinite(sums[j])) code=3;
                info[first+j]=code;
                if (!code) ias[first+j]=sums[j];
            }
            __syncthreads();
        }
    }
};

template<int N,class T>
__global__ void angles(const int *off,const Point<T> *tx,const Point<T> *sx,const Point<T> *ds,
                       const Point<T> *ends,const Point<T> *q,typename Angle<T>::Rule rule,
                       const int *levels,const Complex<T> *roots,T *ias,int *info) {
    Angle<T>::template evaluate<N>(off,tx,sx,ds,ends,q,rule,levels,roots,ias,info);
}

template<class T> int enqueue(int patches,int order,const int *offsets,const T *tx,
    const T *sxbd,const T *deriv,const T *weights,const T *ends,
    const T *gauge,const T *gl,const T *wgl,const T *leg,
    const int *levels,const void *roots,
    T *ias,int *info,void *stream) {
    using V=Point<T>;
    using Z=Complex<T>;
    static_assert(sizeof(V)==3*sizeof(T) && sizeof(Z)==2*sizeof(T));
    if (patches<0 || (order!=16 && order!=24)) return cudaErrorInvalidValue;
    if (!patches) return cudaSuccess;
    if (!offsets || !tx || !sxbd || !deriv || !weights || !ends || !gauge || !gl || !wgl ||
        !leg || !levels || !roots || !ias || !info) return cudaErrorInvalidValue;
    typename Angle<T>::Rule rule{weights,gl,wgl,leg};
    auto launch=[&](auto n) {
        angles<decltype(n)::value><<<patches,threads,0,static_cast<cudaStream_t>(stream)>>>(
            offsets,reinterpret_cast<const V *>(tx),reinterpret_cast<const V *>(sxbd),
            reinterpret_cast<const V *>(deriv),reinterpret_cast<const V *>(ends),
            reinterpret_cast<const V *>(gauge),rule,levels,static_cast<const Z *>(roots),ias,info);
    };
    if (order==16) launch(std::integral_constant<int,16>{});
    else launch(std::integral_constant<int,24>{});
    return cudaGetLastError();
}
} // namespace sa16

extern "C" int sa16_cuda_angle_r64(int patches,int order,const int *offsets,const double *tx,
    const double *sxbd,const double *deriv,const double *weights,const double *ends,
    const double *gauge,const double *gl,const double *wgl,const double *leg,
    const double * /*hi*/,const double * /*lo*/,const int *levels,const void *roots,
    double *ias,int *info,void *stream) {
    return sa16::enqueue(patches,order,offsets,tx,sxbd,deriv,weights,ends,gauge,
                         gl,wgl,leg,levels,roots,ias,info,stream);
}

extern "C" int sa16_cuda_angle_r32(int patches,int order,const int *offsets,const float *tx,
    const float *sxbd,const float *deriv,const float *weights,const float *ends,
    const float *gauge,const float *gl,const float *wgl,const float *leg,
    const int *levels,const void *roots,
    float *ias,int *info,void *stream) {
    return sa16::enqueue(patches,order,offsets,tx,sxbd,deriv,weights,ends,gauge,
                         gl,wgl,leg,levels,roots,ias,info,stream);
}
