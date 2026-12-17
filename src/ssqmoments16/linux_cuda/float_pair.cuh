#pragma once
#include <cuda_runtime.h>

namespace ssq32 {
// Compensate cancellation in the short forward recurrence using binary32
// arithmetic only. Keep --fmad=false and recover product errors explicitly.
struct Pair { float h,l; };
__device__ inline Pair norm(float a,float b) {
    float s=a+b;
    return {s,b-(s-a)};
}
__device__ inline Pair sum(float a,float b) {
    float s=a+b,d=s-a;
    return {s,(a-(s-d))+(b-d)};
}
__device__ inline Pair operator+(Pair x,Pair y) {
    Pair s=sum(x.h,y.h);
    return norm(s.h,s.l+(x.l+y.l));
}
__device__ inline Pair operator-(Pair x,Pair y) {
    return x+Pair{-y.h,-y.l};
}
__device__ inline Pair prod(float x,float y) {
    float p=x*y;
    return {p,__fmaf_rn(x,y,-p)};
}
__device__ inline Pair operator*(Pair x,Pair y) {
    Pair p=prod(x.h,y.h);
    return norm(p.h,p.l+__fmaf_rn(x.h,y.l,x.l*y.h));
}
__device__ inline Pair operator*(float x,Pair y) {
    Pair p=prod(x,y.h);
    return norm(p.h,__fmaf_rn(x,y.l,p.l));
}
__device__ inline Pair operator/(Pair x,Pair y) {
    float q=x.h/y.h, r=__fmaf_rn(-q,y.h,x.h)+__fmaf_rn(-q,y.l,x.l);
    return norm(q,r/y.h);
}
__device__ inline Pair reciprocal(int k) {
    float r=1.0f/k;
    return {r,r*__fmaf_rn(-r,float(k),1.0f)};
}
__device__ inline Pair root(Pair x) {
    float r=sqrtf(x.h);
    return norm(r,(__fmaf_rn(-r,r,x.h)+x.l)/(2*r));
}
__device__ inline Pair logarithm(Pair x) {
    // Scale to [1/sqrt(2),sqrt(2)) then evaluate 2 atanh((m-1)/(m+1)).
    constexpr Pair ln2{0x1.62e43p-1f,-0x1.05c61p-29f};
    unsigned bits=__float_as_uint(x.h);
    int e=int(bits>>23)-127+int((bits&0x7fffffu)>=0x3504f3u);
    float scale=__uint_as_float((127-e)<<23);
    Pair m{x.h*scale,x.l*scale};
    Pair t=(m-Pair{1,0})/(m+Pair{1,0});
    Pair u=t*t;
    float tail=1.0f/19;
    #pragma unroll
    for(int k=17;k>=9;k-=2) tail=__fmaf_rn(tail,u.h,1.0f/k);
    Pair p{tail,0};
    #pragma unroll
    for(int k=7;k>=1;k-=2) p=reciprocal(k)+u*p;
    return float(e)*ln2+2.0f*(t*p);
}
} // namespace ssq32
