// Order 8: singularity swap weights on the three edges of a patch, for device code. The
// CPU has them in line3_weights8.f90.
#pragma once
#include "../../ssqmoments16/linux_cuda/single_root_moments8.cuh"

namespace line8 {
using rf8::Complex;
using rf8::dot;

template<class T> struct Weights {
    T w1[24],swap[24];                                 // weights of 1/R, and of 1/|t-z| at a swap
    Complex<T> z[3],k3[3],k5[3];                       // roots, and the remainders of 1/R^3 and 1/R^5
    int rfc[3];                                        // 0 plain rule, 4 singularity swap, 3 no root
};

// For the target x, with the edge nodes y and the edges through them. A root inside the
// Bernstein ellipse 4.9 takes the singularity swap, the others the plain rule. power is the
// highest one of 1/R that the layer needs. Returns the number of edges without a root.
template<class T> __device__ inline int ssq_weights(const T *gl,const T *wgl,const T (*hi)[8],const T (*y)[3],const rf8::Edge<T> *edge,
    const T *x,int power,Weights<T>& e)
{
    using std::sqrt;
    constexpr double rho=4.9;
    constexpr T major=T(.5*(rho+1/rho)),minor=T(.5*(rho-1/rho));
    int failures=0;
    for(int k=0;k<3;++k) {
        T r2[8],*w1=e.w1+8*k,*swap=e.swap+8*k;
        for(int j=0;j<8;++j) {
            const T *s=y[8*k+j],d[3]={s[0]-x[0],s[1]-x[1],s[2]-x[2]};
            r2[j]=dot(d,d);
        }
        const bool found=rf8::edge_root(edge[k],x,e.z[k]);
        const Complex<T> z=e.z[k];
        const T u=z.re/major,v=z.im/minor;
        e.rfc[k]=!found ? 3:u*u+v*v<1 ? 4:0;
        failures+=!found;
        e.k3[k]=e.k5[k]={0,0};
        if(e.rfc[k]!=4) {
            for(int j=0;j<8;++j) { w1[j]=wgl[j]/sqrt(r2[j]); swap[j]=0; }
            continue;
        }
        ssq8::remainder_moments(z,gl,hi,power,swap,e.k3[k],e.k5[k]);
        for(int j=0;j<8;++j) {
            const T d=gl[j]-z.re;
            w1[j]=swap[j]*sqrt(d*d+z.im*z.im)/sqrt(r2[j]);
        }
    }
    return failures;
}
}
