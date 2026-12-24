// Order 8: the root of the squared distance on one edge, for device code. The CPU has it in rootfinder8.f90.
// The other order-8 headers of the line quadrature take their complex numbers from here.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace rf8 {
template<class T> struct Complex { T re,im; };
template<class T> __device__ inline Complex<T> operator+(Complex<T> a,Complex<T> b) { return {a.re+b.re,a.im+b.im}; }
template<class T> __device__ inline Complex<T> operator-(Complex<T> a,Complex<T> b) { return {a.re-b.re,a.im-b.im}; }
template<class T> __device__ inline Complex<T> operator-(Complex<T> a) { return {-a.re,-a.im}; }
template<class T> __device__ inline Complex<T> operator*(Complex<T> a,Complex<T> b) { return {a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re}; }
template<class T> __device__ inline Complex<T> scale(T a,Complex<T> b) { return {a*b.re,a*b.im}; }
template<class T> __device__ inline Complex<T> conj(Complex<T> a) { return {a.re,-a.im}; }
template<class T> __device__ inline T norm2(Complex<T> a) { return a.re*a.re+a.im*a.im; }
template<class T> __device__ inline Complex<T> inverse(Complex<T> a) { const T s=1/norm2(a); return {s*a.re,-s*a.im}; }
template<class T> __device__ inline Complex<T> root(Complex<T> a)
{
    using std::sqrt; using std::fabs;
    const T r=sqrt(norm2(a)),t=sqrt(T(.5)*(r+fabs(a.re)));
    if(!(t>0)) return {0,0};
    const T s=T(.5)*fabs(a.im)/t;
    if(a.re>=0) return {t,a.im<0 ? -s:s};
    return {s,a.im<0 ? -t:t};
}

template<class A,class B> __device__ inline auto dot(const A *a,const B *b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }

template<class T> struct Limits;
template<> struct Limits<double> { static constexpr double height=1e-15,step2=1e-24,floor2=1e-60; };
template<> struct Limits<float> { static constexpr float height=5e-7f,step2=1e-11f,floor2=1e-26f; };

// An edge y(t), -1<t<1, of degree 7: its powers of t, the first two Legendre
// coefficients, the square of the second, and the size of the higher ones over it.
template<class T> struct Edge { T poly[8][3],middle[3],slope[3],slope2,bow2; };

// Legendre coefficients to powers of t
__device__ inline void powers(const double *c,double *p)
{
    p[0]=c[0]-.5*c[2]+.375*c[4]-.3125*c[6];
    p[1]=c[1]-1.5*c[3]+1.875*c[5]-2.1875*c[7];
    p[2]=1.5*c[2]-3.75*c[4]+6.5625*c[6];
    p[3]=2.5*c[3]-8.75*c[5]+19.6875*c[7];
    p[4]=4.375*c[4]-19.6875*c[6];
    p[5]=7.875*c[5]-43.3125*c[7];
    p[6]=14.4375*c[6];
    p[7]=26.8125*c[7];
}

// The edge through y at the GL8 nodes. legendre(node,degree) takes values there to coefficients.
__device__ inline void fit_edge(const double (*legendre)[8],const double (*y)[3],Edge<double>& e)
{
    double c[3][8],p[3][8],bow=0;
    for(int k=0;k<3;++k) {
        for(int i=0;i<8;++i) {
            c[k][i]=0;
            for(int j=0;j<8;++j) c[k][i]+=legendre[j][i]*y[j][k];
        }
        powers(c[k],p[k]);
    }
    e.slope2=c[0][1]*c[0][1]+c[1][1]*c[1][1]+c[2][1]*c[2][1];
    for(int i=2;i<8;++i)
        bow+=1.5*(i*(i-1))*(i*(i-1))*(p[0][i]*p[0][i]+p[1][i]*p[1][i]+p[2][i]*p[2][i])/e.slope2;
    e.bow2=bow;
    for(int k=0;k<3;++k) {
        e.middle[k]=c[k][0]; e.slope[k]=c[k][1];
        for(int i=0;i<8;++i) e.poly[i][k]=p[k][i];
    }
}

// The root with Im > 0 of |y(t)-x|^2 = 0 on the edge e. A step solves the
// linear part of the edge exactly, so nearby conjugate roots do no harm.
template<class T> __device__ inline bool edge_root(const Edge<T>& e,const T *x,Complex<T>& z)
{
    using std::fabs; using std::sqrt;
    using L=Limits<T>;
    const T (*c)[3]=e.poly,*middle=e.middle,*slope=e.slope,slope2=e.slope2;
    const T off[3]={x[0]-middle[0],x[1]-middle[1],x[2]-middle[2]};
    z={dot(off,slope)/slope2,0};
    const auto step=[&](int n,Complex<T>& dz,Complex<T>& s) {
        Complex<T> f{0,0},g{0,0},a{0,0};
        for(int k=0;k<3;++k) {
            Complex<T> p{c[n][k],0},d{0,0};
            for(int i=n-1;i>0;--i) { d=d*z+p; p=p*z; p.re+=c[i][k]; }
            d=d*z+p; p=p*z; p.re+=c[0][k]-x[k];
            f=f+p*p; g=g+p*d; a=a+d*d;
        }
        s=root(g*g-a*f);
        if(s.im<0) s=-s;
        if(s.im<T(1e-30)) s.im=T(1e-30);
        dz=-(f*inverse(g+s));
    };
    const auto move=[&](Complex<T> dz) {
        z=z+dz;
        z.im=fabs(z.im);
        if(!(z.im>L::height)) z.im=L::height;
    };
    // A second attempt starts from the root of the straight edge, without the lower degrees.
    const Complex<T> start=z;
    for(int attempt=0;attempt<2;++attempt) {
        Complex<T> dz,s;
        if(!attempt) {
            step(3,dz,s); move(dz);
            step(5,dz,s); move(dz);
        } else {
            const T d[3]={off[0]-start.re*slope[0],off[1]-start.re*slope[1],off[2]-start.re*slope[2]};
            z={start.re,sqrt(dot(d,d)/slope2)};
            if(!(z.im>L::height)) z.im=L::height;
        }
        for(int it=0;it<12;++it) {
            step(7,dz,s);
            const T longest=1+z.im,length2=norm2(dz);
            if(attempt && length2>longest*longest) dz=scale(longest/sqrt(length2),dz);
            move(dz);
            const T step2=norm2(dz);
            Complex<T> f{0,0};
            for(int k=0;k<3;++k) {
                Complex<T> p{c[7][k],0};
                for(int i=6;i>0;--i) { p=p*z; p.re+=c[i][k]; }
                p=p*z; p.re+=c[0][k]-x[k];
                f=f+p*p;
            }
            dz=scale(T(-.5),f*inverse(s));
            if(attempt && norm2(dz)>step2) continue;
            move(dz);
            if(4*e.bow2*step2*norm2(dz)<=L::step2*z.im*z.im+L::floor2) return true;
        }
    }
    return false;
}
}
