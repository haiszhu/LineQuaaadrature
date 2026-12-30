// Order 8: tensor weights at the edge nodes of a patch, for device code. The CPU has them
// in lap3d_edge_weights.f90.
#pragma once
#include "line3_weights8.cuh"

namespace line8 {
// Values at the root z of one edge from those at its nodes.
template<class T> struct RootValues {
    Complex<T> l[8],dl[8],r[4],dr[4],h,dh;           // cardinal functions, r and r.a, H = R^2/|t-z|^2
};
template<class T> __device__ inline void root_values(const T *gl,const T *bary,Complex<T> z,const T (*r)[4],const T *r2,bool slope,RootValues<T>& s)
{
    Complex<T> inv[8],sum{0,0};
    T hn[8];
    for(int j=0;j<8;++j) {
        const T u=z.re-gl[j],d=1/(u*u+z.im*z.im);
        inv[j]={u*d,-z.im*d};
        hn[j]=r2[j]*d;
        s.l[j]=scale(bary[j],inv[j]);
        sum=sum+s.l[j];
    }
    sum=inverse(sum);
    s.h={0,0};
    for(int c=0;c<4;++c) s.r[c]={0,0};
    for(int j=0;j<8;++j) {
        s.l[j]=s.l[j]*sum;
        s.h=s.h+scale(hn[j],s.l[j]);
        for(int c=0;c<4;++c) s.r[c]=s.r[c]+scale(r[j][c],s.l[j]);
    }
    if(!slope) return;
    // The derivatives sum to zero: that of the node next to z comes from the others.
    Complex<T> w{0,0},rest{0,0};
    int next=0;
    for(int j=0;j<8;++j) {
        w=w+s.l[j]*inv[j];
        if(j<7 && z.re>T(.5)*(gl[j]+gl[j+1])) next=j+1;
    }
    for(int c=0;c<4;++c) s.dr[c]={0,0};
    for(int j=0;j<8;++j) {
        if(j==next) continue;
        s.dl[j]=s.l[j]*(w-inv[j]);
        rest=rest+s.dl[j];
        for(int c=0;c<4;++c) s.dr[c]=s.dr[c]+scale(r[j][c]-r[next][c],s.dl[j]);
    }
    s.dl[next]=-rest;
    s.dh={0,0};
    for(int j=0;j<8;++j) s.dh=s.dh+scale(hn[j],s.dl[j]);
}
template<class T> __device__ inline Complex<T> power32(Complex<T> a) { return a*root(a); }

// With r = y-x, V = r/R^3, Q = r r/R^3, T = r r r/R^5 and the target normal a, the layers need
//   lap3ddlpn  V       sto3ddlp   Q
//   sto3dslpn  Q a     sto3ddlpn  V, Q a, T a
// A symmetric tensor has the order xx, xy, xz, yy, yz, zz.
enum class Tensor { none,lap3ddlpn,sto3ddlp,sto3dslpn,sto3ddlpn };
__host__ __device__ constexpr int components(Tensor k)
{
    return k==Tensor::none ? 0:k==Tensor::sto3ddlp ? 6:k==Tensor::sto3ddlpn ? 12:3;
}
__host__ __device__ constexpr int power(Tensor k) { return k==Tensor::none ? 1:k==Tensor::sto3ddlpn ? 5:3; }

// out(24,components) from the weights e of 1/R
// Not inline: nvcc 12.4 at -O3 gives wrong Stokes DLPn weights when both this and
// qa8::stokes_rows are part of one function.
template<class T,Tensor kernel> __device__ __noinline__ void tensor_weights(const T *gl,const T *bary,const T (*y)[3],const T *x,const T *a,
    const Weights<T>& e,T (*out)[24])
{
    constexpr bool all=kernel==Tensor::sto3ddlpn;
    for(int k=0;k<3;++k) {
        T r[8][4],r2[8];
        for(int j=0;j<8;++j) {
            const T *s=y[8*k+j];
            for(int c=0;c<3;++c) r[j][c]=s[c]-x[c];
            r2[j]=dot(r[j],r[j]);
            r[j][3]=kernel==Tensor::sto3dslpn || all ? dot(a,r[j]):T(0);
        }
        const bool swap=e.rfc[k]==4;
        RootValues<T> s;
        Complex<T> u[12],du[6];
        if(swap) {
            root_values(gl,bary,e.z[k],r,r2,all,s);
            // Restore r(z).r(z) = 0: the real part at right angles to the imaginary one, and as long
            T ab=0,bb=0,aa=0;
            for(int c=0;c<3;++c) { ab+=s.r[c].re*s.r[c].im; bb+=s.r[c].im*s.r[c].im; }
            for(int c=0;c<3;++c) { s.r[c].re-=ab/bb*s.r[c].im; aa+=s.r[c].re*s.r[c].re; }
            for(int c=0;c<3;++c) s.r[c].re*=sqrt(bb/fmax(aa,(sizeof(T)==8 ? T(1e-32):T(1e-14))*bb));
            if constexpr(kernel==Tensor::sto3dslpn || all) s.r[3]=scale(a[0],s.r[0])+scale(a[1],s.r[1])+scale(a[2],s.r[2]);
            const T iz=1/e.z[k].im;
            const Complex<T> h1=inverse(s.h),h3=power32(h1),c3=scale(iz,e.k3[k]*h3);
            if constexpr(kernel==Tensor::lap3ddlpn) for(int c=0;c<3;++c) u[c]=c3*s.r[c];
            else if constexpr(kernel==Tensor::sto3ddlp) {
                for(int c=0,at=0;c<3;++c) for(int b=c;b<3;++b) u[at++]=c3*s.r[c]*s.r[b];
            } else {
                const Complex<T> za=c3*s.r[3];
                for(int c=0;c<3;++c) u[all ? 3+c:c]=za*s.r[c];
                if constexpr(all) {
                    const Complex<T> h5=scale(iz,h3*h1),eta{T(.5)*iz*e.k3[k].im,T(-.5)*iz*e.k3[k].re},c5=h5*eta;
                    const Complex<T> kk=h5*Complex<T>{e.k5[k].re-eta.im*iz,e.k5[k].im}+scale(T(-2.5),c5*(s.dh*h1));
                    const Complex<T> ka=kk*s.r[3]+c5*s.dr[3],ca=c5*s.r[3];
                    for(int c=0,at=0;c<3;++c) {
                        const Complex<T> k1=ka*s.r[c]+ca*s.dr[c],c1=ca*s.r[c];
                        u[c]=c3*s.r[c];
                        for(int b=c;b<3;++b,++at) { u[6+at]=k1*s.r[b]+c1*s.dr[b]; du[at]=c1*s.r[b]; }
                    }
                }
            }
        }
        for(int j=0;j<8;++j) {
            const int i=8*k+j;
            const T w3=e.w1[i]/r2[j],*q=r[j];
            T v[12];
            if constexpr(kernel==Tensor::lap3ddlpn) for(int c=0;c<3;++c) v[c]=w3*q[c];
            else if constexpr(kernel==Tensor::sto3ddlp) {
                for(int c=0,at=0;c<3;++c) for(int b=c;b<3;++b) v[at++]=w3*q[c]*q[b];
            } else {
                for(int c=0;c<3;++c) v[all ? 3+c:c]=w3*q[3]*q[c];
                if constexpr(all) {
                    const T w5=w3/r2[j]*q[3];
                    for(int c=0,at=0;c<3;++c) { v[c]=w3*q[c]; for(int b=c;b<3;++b) v[6+at++]=w5*q[c]*q[b]; }
                }
            }
            for(int c=0;c<components(kernel);++c) {
                if(swap) {
                    v[c]+=(s.l[j]*u[c]).im;
                    if constexpr(all) if(c>5) v[c]+=(s.dl[j]*du[c-6]).im;
                }
                out[c][i]=v[c];
            }
        }
    }
}
}
