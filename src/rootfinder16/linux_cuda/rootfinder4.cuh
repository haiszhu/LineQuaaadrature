// Order 4: the level of an edge and the root of the squared distance on it, for device code. The CPU has them in rootfinder.f90 and
// linepot16's line3_weights4.c. The other order-4 headers of the line quadrature take their vectors from here.
#pragma once
#include "rootfinder8.cuh"

namespace rf4 {
using rf8::Complex;
constexpr int ng=8;                                    // an edge has degree 7, through eight nodes

template<class T> struct V3 { T x,y,z; };
template<class T> __device__ inline Complex<T> operator*(T a,Complex<T> b) { return {a*b.re,a*b.im}; }
template<class T> __device__ inline V3<T> operator+(V3<T> a,V3<T> b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
template<class T> __device__ inline V3<T> operator-(V3<T> a,V3<T> b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
template<class S,class T> __device__ inline auto operator*(S a,V3<T> b) { return V3<decltype(a*b.x)>{a*b.x,a*b.y,a*b.z}; }
template<class S,class T> __device__ inline auto dot(V3<S> a,V3<T> b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
template<class S,class T> __device__ inline auto cross(V3<S> a,V3<T> b)
{
    return V3<decltype(a.x*b.x)>{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
template<class T,class A> __device__ inline V3<T> load(const A *a) { return {T(a[0]),T(a[1]),T(a[2])}; }

// The powers of an edge less the target x, about t0. The constant is as small as the distance and its rounding errors are too, so
// that a root t0+z, |z| about the distance, has all its digits.
template<class T> __device__ inline void recenter(const double (*power)[3],const double *x,double t0,V3<T> *c)
{
    V3<double> v[ng];
    for(int i=0;i<ng;++i) v[i]=load<double>(power[i]);
    v[0]=v[0]-load<double>(x);
    if(t0!=0) for(int k=0;k<ng-1;++k) for(int i=ng-2;i>=k;--i) v[i]=v[i]+t0*v[i+1];
    for(int i=0;i<ng;++i) c[i]={T(v[i].x),T(v[i].y),T(v[i].z)};
}
// A real vector as one of S. nvcc 12.4 loses the zero of Complex<T>{x} inside a V3, so both parts are written out.
template<class T> __device__ inline void set(T& a,T b) { a=b; }
template<class T> __device__ inline void set(Complex<T>& a,T b) { a.re=b; a.im=0; }
template<class S,class T> __device__ inline V3<S> lift(V3<T> a) { V3<S> b; set(b.x,a.x); set(b.y,a.y); set(b.z,a.z); return b; }
// The edge at t, and its slope
template<class T,class S> __device__ inline V3<S> edge_at(const V3<T> *c,S t,V3<S>& slope)
{
    V3<S> v=lift<S>(c[ng-1]);
    slope=lift<S>(V3<T>{0,0,0});
    for(int i=ng-2;i>=0;--i) { slope=t*slope+v; v=t*v+lift<S>(c[i]); }
    return v;
}

// The level of an edge: the coarsest of 1 to 4 panels whose ellipses the root a+ib is outside of, 0 to 3, or 4 for the singularity
// swap. The root is seen from the panel next to it. An ellipse is wider by the edge's bend, and for the higher powers of 1/R.
template<class T> __device__ inline int edge_level(T a,T b2,T bend,int power)
{
    using std::exp; using std::fabs; using std::floor;
    for(int n=1;n<=4;++n) {
        const T u=fabs(a)+1,k=floor(u*n/2),local=n*u-2*(k<n-1 ? k:T(n-1))-1;
        const T rho=exp((power>1 ? T(9+(power-1)/2):T(7.6))/8+n*bend),e=2/(rho+1/rho),s=2*n/(rho-1/rho);
        if(local*local*e*e+b2*s*s>=1) return n-1;
    }
    return 4;
}

// The parameter t0 of an edge c next to the target, which is at 0
template<class T> __device__ inline T nearest(const V3<T> *c)
{
    T t0=0;
    for(int it=0;it<3;++it) {
        V3<T> d;
        const V3<T> v=edge_at(c,t0,d);
        t0-=dot(v,d)/dot(d,d);
        t0=t0<T(-1.5) ? T(-1.5):t0>T(1.5) ? T(1.5):t0;
    }
    return t0;
}
// The root z of R^2 with Im z > 0 of an edge c about t0. A step solves the linear part of the edge exactly,
//   dz = -F/(G+S),  S^2 = G^2-A F,  F = r.r,  G = r.r',  A = r'.r',
// so its error is the curvature times dz^2 however close the two conjugate roots are. False if the last step is not small.
template<class T> __device__ inline bool distance_root(const V3<T> *c,Complex<T>& z)
{
    using std::sqrt; using std::fabs;
    Complex<T> step{0,0};
    z={0,0};
    for(int it=0;it<(sizeof(T)==8 ? 6:5);++it) {
        V3<Complex<T>> d;
        const V3<Complex<T>> p=edge_at(c,z,d);
        const Complex<T> f=dot(p,p),g=dot(p,d);
        Complex<T> s=rf8::root(g*g-dot(d,d)*f);
        if(s.im<0) s=-s;
        step=-(f*rf8::inverse(g+s));
        z=z+step;
        z.im=fabs(z.im)>T(1e-12) ? fabs(z.im):T(1e-12);
    }
    return sqrt(rf8::norm2(step))<=T(1e-3)*z.im+T(1e-6);
}
}
