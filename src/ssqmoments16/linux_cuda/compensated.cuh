#pragma once
#include <cuda_runtime.h>

namespace ssq16 {
// Each operation uses binary64. Preserve the low word through the recurrence,
// then round once per monomial to match the portable Fortran interface.
struct DD {
    double h, l;
};

__device__ inline DD renorm(double a, double b) {
    double s=a+b;
    return {s,b-(s-a)};
}
__device__ inline DD two_sum(double a, double b) {
    // FastTwoSum needs the larger magnitude first. For finite binary64,
    // shifting the unsigned encoding discards the sign while preserving
    // magnitude order, including for subnormals. Keep all 63 magnitude bits.
    auto ax=static_cast<unsigned long long>(__double_as_longlong(a))<<1;
    auto bx=static_cast<unsigned long long>(__double_as_longlong(b))<<1;
    double large=ax<bx ? b:a, small=ax<bx ? a:b;
    double s=a+b;
    return {s,small-(s-large)};
}
__device__ inline DD prod(double a, double b) {
    double p=a*b;
    return {p,__fma_rn(a,b,-p)};
}
__device__ inline DD operator+(DD a, DD b) {
    DD s=two_sum(a.h,b.h);
    return renorm(s.h,s.l+(a.l+b.l));
}
__device__ inline DD operator-(DD a, DD b) {
    return a+DD{-b.h,-b.l};
}
__device__ inline DD operator*(DD a, DD b) {
    DD p=prod(a.h,b.h);
    return renorm(p.h,p.l+__fma_rn(a.h,b.l,a.l*b.h));
}
__device__ inline DD operator*(double a, DD b) {
    DD p=prod(a,b.h);
    return renorm(p.h,__fma_rn(a,b.l,p.l));
}
__device__ inline DD operator/(DD a, DD b) {
    double q=a.h/b.h;
    double rem=__fma_rn(-q,b.h,a.h)+__fma_rn(-q,b.l,a.l);
    return renorm(q,rem/b.h);
}
__device__ inline DD root(DD x) {
    double s=sqrt(x.h);
    return renorm(s,(__fma_rn(-s,s,x.h)+x.l)/(2*s));
}
__device__ inline DD reciprocal(int k) {
    double r=1.0/k;
    return {r,r*__fma_rn(-r,double(k),1.0)};
}

// Positive normal x. Reduce x = 2^e m, |(m-1)/(m+1)| <= 0.172.
// Evaluate log(m) = 2 atanh(r) through r^41. The discarded tail is
// bounded by 2*0.172^43/(43*(1-0.172^2)) < 7e-35.
__device__ inline DD logarithm(DD x) {
    constexpr DD ln2{0x1.62e42fefa39efp-1,0x1.abc9e3b39803fp-56};
    unsigned long long bits=__double_as_longlong(x.h);
    int e=int(bits>>52)-1023;
    if ((bits & 0xfffffffffffffULL)>=0x6a09e667f3bcdULL) ++e;
    double scale=__longlong_as_double((1023LL-e)<<52);
    DD m{x.h*scale,x.l*scale};
    DD r=(m-DD{1,0})/(m+DD{1,0});
    DD u=r*r;
    double tail=1.0/41;
    #pragma unroll
    for (int k=39;k>=21;k-=2) tail=__fma_rn(u.h,tail,1.0/k);
    DD p{tail,0};
    #pragma unroll
    for (int k=19;k>=1;k-=2) p=reciprocal(k)+u*p;
    return double(e)*ln2+2.0*(r*p);
}
} // namespace ssq16
