// Order 8: the moments of one edge root, for device code. The CPU has them in single_root_moments8.f90.
#pragma once
#include "../../rootfinder16/linux_cuda/rootfinder8.cuh"

namespace ssq8 {
using rf8::Complex;

// The weights w at the GL8 nodes that give the moments of t^i/|t-z| for i<8, upward in i.
// hi(power,node) takes moments to weights. For power 3 and 5 also the remainders k3 and k5
// of 1/|t-z|^3 and 1/|t-z|^5 after the same weights: the moment of t-Re z, and Im z times
// that of 1.
template<class T> __device__ inline void remainder_moments(Complex<T> z,const T *gl,const T (*hi)[8],int power,T *w,Complex<T>& k3,Complex<T>& k5)
{
    using std::sqrt; using std::fabs; using std::log;
    const T a=z.re,b=z.im,u1=1+a,u2=1-a,h1=sqrt(u1*u1+b*b),h2=sqrt(u2*u2+b*b),s1=h1+fabs(u1),s2=h2+fabs(u2);
    T m[8];
    m[0]=u1<0 ? log(s2/s1):u2<0 ? log(s1/s2):log(s1*(s2/(b*b)));
    m[1]=h2-h1+a*m[0];
    for(int i=2;i<8;++i) m[i]=(h2+(i%2 ? -h1:h1)+(2*i-1)*a*m[i-1]-(i-1)*(a*a+b*b)*m[i-2])/T(i);
    T c3=0,s3=0,c5=0,s5=0;
    for(int j=0;j<8;++j) {
        w[j]=0;
        for(int i=0;i<8;++i) w[j]+=hi[i][j]*m[i];
        const T d=gl[j]-a,q=d*d+b*b,o=w[j]/q,o2=o/q;
        c3+=o*d; s3+=o; c5+=o2*d; s5+=o2;
    }
    if(power<3) return;
    T im,im5;
    if(u1<0 || u2<0) {
        im=-4*a/(h1*h2*(u2*h1-u1*h2));
        const T t1=(2*h1+fabs(u1))/(3*h1*h1*h1*s1*s1),t2=(2*h2+fabs(u2))/(3*h2*h2*h2*s2*s2);
        im5=fabs(t1-t2);
    } else {
        im=(u2*h1+u1*h2)/(h1*h2*b*b);
        im5=(u1/(h1*h1*h1)+u2/(h2*h2*h2)+2*im)/(3*b*b);
    }
    k3={(h2-h1)/(h1*h2)-c3,b*(im-s3)};
    if(power>3) k5={(1/(h1*h1*h1)-1/(h2*h2*h2))/3-c5,b*(im5-s5)};
}
}
