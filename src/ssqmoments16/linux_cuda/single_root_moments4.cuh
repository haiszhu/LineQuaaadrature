// Order 4: the moments of one edge root, for device code. The CPU has them in single_root_moments.f90.
#pragma once
#include "../../rootfinder16/linux_cuda/rootfinder4.cuh"

namespace ssq4 {
using rf4::Complex; using rf4::V3; using rf4::ng;

// The swap 1/R = g/|t-z|: for the factor 1/|t-z| the rule lambda is exact with degree 7. tau are the nodes less t0,
// q = |t-t0-z|^2 and h = R^2/q there. The weights of 1/R are lambda/sqrt(h).
template<class T> struct Swap { V3<T> r[ng]; T lambda[ng],tau[ng],q[ng],h[ng]; };

// c is the edge about t0, less the target. leg(i,k) = (k+1/2) P_k(t_i) w_i.
template<class T> __device__ inline void swap_moments(const double *gl,const T (*leg)[ng],const V3<T> *c,T t0,Complex<T> z,Swap<T>& s)
{
    using std::sqrt; using std::log; using std::fabs;
    const T a=z.re,b=z.im,whole=t0+a,u1=(1+t0)+a,u2=(1-t0)-a,b2=b*b,r1=sqrt(u1*u1+b2),rr=sqrt(u2*u2+b2);
    const T s1=r1+fabs(u1),s2=rr+fabs(u2),size=whole*whole+b2;
    // The moments of P_k(t)/|t-z|. That d/dt (P_(k+1)-P_(k-1)) |t-z| integrates to zero gives them upward in k.
    T m[ng];
    m[0]=log(u1<0 ? s2/s1:u2<0 ? s1/s2:s1*(s2/b2));
    m[1]=-4*whole/(r1+rr)+whole*m[0];
    m[2]=T(.75)*(rr+r1+3*whole*m[1]-(size+T(2/3.))*m[0]);
    for(int k=1;k<ng-2;++k) {
        const T middle=T((k+1)*(k+2))/(2*k+3)+T(k*(k-1))/(2*k-1)+(2*k+1)*size;
        const T old=k>1 ? T((k-1)*(k-1))/(2*k-1)*m[k-2]:T(0);
        m[k+2]=T(2*k+3)/((k+2)*(k+2))*(whole*((2*k+3)*m[k+1]+(2*k-1)*m[k-1])-middle*m[k]-old);
    }
    for(int i=0;i<ng;++i) {
        V3<T> slope;
        s.lambda[i]=0;
        for(int k=0;k<ng;++k) s.lambda[i]+=leg[i][k]*m[k];
        s.tau[i]=T(gl[i]-double(t0));
        s.q[i]=(s.tau[i]-a)*(s.tau[i]-a)+b2;
        s.r[i]=rf4::edge_at(c,s.tau[i],slope);
        s.h[i]=dot(s.r[i],s.r[i])/s.q[i];
    }
}

// What the rule lambda leaves of 1/|t-z|^3 and 1/|t-z|^5: the moment of t-Re z, and Im z times that of 1.
template<class T> __device__ inline void remainder_moments(const Swap<T>& s,T t0,Complex<T> z,Complex<T>& k3,Complex<T>& k5)
{
    using std::sqrt; using std::fabs;
    const T a=z.re,b=z.im,u1=(1+t0)+a,u2=(1-t0)-a,b2=b*b,h1=sqrt(u1*u1+b2),h2=sqrt(u2*u2+b2);
    T c3=0,s3=0,c5=0,s5=0,im,im5;
    for(int i=0;i<ng;++i) {
        const T d=s.tau[i]-a,o=s.lambda[i]/s.q[i],o2=o/s.q[i];
        c3+=o*d; s3+=o; c5+=o2*d; s5+=o2;
    }
    if(u1<0 || u2<0) {
        const T s1=h1+fabs(u1),s2=h2+fabs(u2);
        im=-4*(t0+a)/(h1*h2*(u2*h1-u1*h2));
        im5=fabs((2*h1+fabs(u1))/(3*h1*h1*h1*s1*s1)-(2*h2+fabs(u2))/(3*h2*h2*h2*s2*s2));
    } else {
        im=(u2*h1+u1*h2)/(h1*h2*b2);
        im5=(u1/(h1*h1*h1)+u2/(h2*h2*h2)+2*im)/(3*b2);
    }
    const T ends=-4*(t0+a)/((h1+h2)*h1*h2);            // 1/h1-1/h2
    k3={ends-c3,b*(im-s3)};
    k5={ends*(1/(h1*h1)+1/(h1*h2)+1/(h2*h2))/3-c5,b*(im5-s5)};
}
}
