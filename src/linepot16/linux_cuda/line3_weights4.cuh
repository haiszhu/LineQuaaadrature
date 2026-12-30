// Order 4: the weights of a patch's three edges, for device code. The CPU has them in line3_weights4.c and, for 1/R^3 and 1/R^5, in
// quatapprox16's orders/vr4.f90. 1/R^p is taken at the nodes of the edge's level, and the numerator is a cubic along the edge
// through its values at the four nodes of the fit.
#pragma once
#include "../../ssqmoments16/linux_cuda/single_root_moments4.cuh"

namespace line4 {
using rf4::Complex; using rf4::V3; using rf4::ng; using rf4::operator*;
constexpr int panels=80;                               // nodes of levels 0 to 3, 8 on each of their 1 to 4 panels

template<class T> struct Tables {
    double gl[ng];
    T leg[ng][ng];                                     // of ssq4::swap_moments
    T panel[panels][2];                                // t and weight
    T cubic[panels+ng][4],mono[4][4];                  // the four cubics at the panels' nodes and at gl, and their powers of t
};
// A target's edges: the weights of 1/R at the four nodes, and the root t0+z at level 4
template<class T> struct Weights { T w1[3][4],t0[3]; Complex<T> z[3]; int level[3]; };

__device__ inline int first_node(int level) { return 4*level*(level+1); }

// edge has the powers of t of the three edges, and power is the highest one of 1/R in the kernel. sign is that of their direction about the normals.
template<class T> __device__ inline void ssq_weights(const Tables<T>& t,const double (*edge)[ng][3],double sign,const double *x,int power,
    Weights<T>& e)
{
    using std::sqrt;
    for(int k=0;k<3;++k) {
        V3<T> c[ng],slope;
        T *w=e.w1[k];
        rf4::recenter(edge[k],x,0,c);
        // The level by the root of the edge's linear part, from its Legendre coefficients up to degree 3
        const V3<T> l0=c[0]+T(1/3.)*c[2]+T(.2)*c[4]+T(1/7.)*c[6],l1=c[1]+T(.6)*c[3]+T(3/7.)*c[5]+T(1/3.)*c[7];
        const V3<T> l2=T(2/3.)*c[2]+T(4/7.)*c[4]+T(10/21.)*c[6],l3=T(.4)*c[3]+T(4/9.)*c[5]+T(14/33.)*c[7];
        const T size2=dot(l1,l1),a=-dot(l0,l1)/size2;
        const V3<T> off=l0+a*l1;
        int level=rf4::edge_level(a,dot(off,off)/size2,sqrt((dot(l2,l2)+dot(l3,l3))/size2),power);
        for(int i=0;i<4;++i) w[i]=0;
        e.t0[k]=0; e.z[k]={0,0};
        if(level==4) {
            const T t0=rf4::nearest(c);
            Complex<T> z;
            V3<T> near[ng];
            rf4::recenter(edge[k],x,t0,near);
            // A pair inside takes the same test with its own root. One that is not found leaves the finest level.
            level=rf4::distance_root(near,z) ? rf4::edge_level(t0+z.re,z.im*z.im,T(0),power):3;
            if(level==4) {
                ssq4::Swap<T> s;
                ssq4::swap_moments(t.gl,t.leg,near,t0,z,s);
                for(int j=0;j<ng;++j) {
                    const T v=T(sign)*s.lambda[j]/sqrt(s.h[j]);
                    for(int i=0;i<4;++i) w[i]+=v*t.cubic[panels+j][i];
                }
                e.t0[k]=t0; e.z[k]=z;
            }
        }
        e.level[k]=level;
        if(level<4) for(int j=first_node(level);j<first_node(level+1);++j) {
            const V3<T> r=rf4::edge_at(c,t.panel[j][0],slope);
            const T v=T(sign)*t.panel[j][1]/sqrt(dot(r,r));
            for(int i=0;i<4;++i) w[i]+=v*t.cubic[j][i];
        }
    }
}

// The integral over edge k of N3/R^3+N5/R^5. At a node f.node takes the four cubics, r and tau = dr/dt with the weights of N3 and
// N5. At level 4 the rest is Im(k3 N3+k50 N5+k51 N5'), and f.root takes the same at the root with d2r/dt2 and the cubics' slopes. With
// H = R^2/|t-z|^2 and K3, K5 of remainder_moments
//   k3 = K3/(b H^(3/2)),  k51 = eta/(b H^(5/2)),  k50 = (K5-Im(eta)/b-5/2 eta H'/H)/(b H^(5/2)),  eta = K3/(2ib),  b = Im z.
template<class T,class F> __device__ inline void line_integral(const Tables<T>& t,const double (*edge)[3],double sign,const double *x,
    const Weights<T>& e,int k,F& f)
{
    using std::sqrt;
    V3<T> c[ng],slope;
    const T t0=e.t0[k];
    rf4::recenter(edge,x,t0,c);
    if(e.level[k]<4) {
        for(int j=first_node(e.level[k]);j<first_node(e.level[k]+1);++j) {
            const V3<T> r=rf4::edge_at(c,t.panel[j][0],slope);
            const T i1=1/sqrt(dot(r,r)),w=T(sign)*t.panel[j][1]*i1*i1*i1;
            f.node(t.cubic[j],r,slope,w,w*i1*i1);
        }
        return;
    }
    const T a=e.z[k].re,b=fmax(e.z[k].im,T(1e-9));         // 1/b^4 has to fit in FP32
    const Complex<T> z{a,b};
    ssq4::Swap<T> s;
    Complex<T> k3,k5,h{0,0},dh{0,0};
    ssq4::swap_moments(t.gl,t.leg,c,t0,z,s);
    ssq4::remainder_moments(s,t0,z,k3,k5);
    for(int j=0;j<ng;++j) {
        rf4::edge_at(c,s.tau[j],slope);
        const T i2=1/dot(s.r[j],s.r[j]),w=T(sign)*s.lambda[j]/sqrt(s.h[j])*i2;
        f.node(t.cubic[panels+j],s.r[j],slope,w,w*i2);
    }
    // H as the quotient of R^2 by (t-z)(t-conj(z)), which has no difference of close numbers
    constexpr int D=ng-1;
    T q[2*D+1];
    q[2*D-1]=q[2*D]=0;
    for(int n=2*D-2;n>=0;--n) {
        T v=0;
        for(int i=n+2>D ? n+2-D:0;i<=(n+2<D ? n+2:D);++i) v+=dot(c[i],c[n+2-i]);
        q[n]=v+2*a*q[n+1]-(a*a+b*b)*q[n+2];
        dh=dh*z+h;
        h=h*z; h.re+=q[n];
    }
    const Complex<T> over=rf8::inverse(h),r3=(T(sign)/b)*(over*rf8::inverse(rf8::root(h))),r5=r3*over,eta{k3.im/(2*b),-k3.re/(2*b)};
    Complex<T> rest=k5-T(2.5)*(eta*dh*over),l[4],dl[4];
    rest.re-=eta.im/b;
    V3<Complex<T>> tau,curve=rf4::lift<Complex<T>>(V3<T>{0,0,0});
    V3<Complex<T>> r=rf4::edge_at(c,z,tau);
    for(int i=D;i>=2;--i) curve=z*curve+rf4::lift<Complex<T>>(T(i*(i-1))*c[i]);
    // Restore r(z).r(z) = 0: the real part at right angles to the imaginary one, and as long
    V3<T> p{r.x.re,r.y.re,r.z.re};
    const V3<T> i{r.x.im,r.y.im,r.z.im};
    const T bb=dot(i,i);
    p=p-(dot(p,i)/bb)*i;
    p=sqrt(bb/fmax(dot(p,p),(sizeof(T)==8 ? T(1e-32):T(1e-14))*bb))*p;
    r.x.re=p.x; r.y.re=p.y; r.z.re=p.z;
    const Complex<T> whole{t0+a,b};
    for(int i=0;i<4;++i) {
        l[i]=dl[i]={0,0};
        for(int n=3;n>=0;--n) { dl[i]=dl[i]*whole+l[i]; l[i]=l[i]*whole; l[i].re+=t.mono[i][n]; }
    }
    f.root(l,dl,r,tau,curve,k3*r3,rest*r5,eta*r5);
}
}
