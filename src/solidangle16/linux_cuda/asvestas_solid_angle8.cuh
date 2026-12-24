// Order 8: the solid angle of a patch from its edges, for device code. The CPU has it in
// asvestas_solid_angle8.f90.
#pragma once
#include "../../rootfinder16/linux_cuda/rootfinder8.cuh"

namespace sa8 {
using rf8::Complex;
using rf8::dot;
constexpr double pi=3.141592653589793238462643383279502884;

// The view along q, the mean normal: two axes across it, and the edges along e1, e2 and q
// from their first nodes, as powers of t.
template<class T> struct Axes { T q[3],e1[3],e2[3],plane[3][8][3],bow2[3],slope[24][2]; };

__device__ inline void project(const double *gl,const double (*legendre)[8],const double *q,const double (*edge)[3],Axes<double>& p)
{
    int least=0;
    for(int a=1;a<3;++a) if(fabs(q[a])<fabs(q[least])) least=a;
    double e1[3]={0,0,0};
    e1[least]=1;
    for(int a=0;a<3;++a) e1[a]-=q[least]*q[a];
    const double s=1/sqrt(dot(e1,e1));
    for(int a=0;a<3;++a) { p.q[a]=q[a]; p.e1[a]=e1[a]*s; }
    p.e2[0]=q[1]*p.e1[2]-q[2]*p.e1[1]; p.e2[1]=q[2]*p.e1[0]-q[0]*p.e1[2]; p.e2[2]=q[0]*p.e1[1]-q[1]*p.e1[0];
    const double *axis[3]={p.e1,p.e2,p.q};
    for(int e=0;e<3;++e) {
        double b[3][8]={},c[3][8],bow=0;
        for(int k=0;k<3;++k) {
            for(int i=0;i<8;++i) for(int j=0;j<8;++j) {
                const double *y=edge[8*e+j],*f=edge[8*e],d[3]={y[0]-f[0],y[1]-f[1],y[2]-f[2]};
                b[k][i]+=legendre[j][i]*dot(axis[k],d);
            }
            rf8::powers(b[k],c[k]);
            for(int i=0;i<8;++i) p.plane[e][i][k]=c[k][i];
        }
        const double r2=c[0][1]*c[0][1]+c[1][1]*c[1][1];
        for(int i=2;i<8;++i) bow+=1.5*(i*(i-1))*(i*(i-1))*(c[0][i]*c[0][i]+c[1][i]*c[1][i])/r2;
        p.bow2[e]=bow;
        for(int j=0;j<8;++j) for(int k=0;k<2;++k) {
            double d=0;
            for(int i=7;i>0;--i) d=d*gl[j]+i*c[k][i];
            p.slope[8*e+j][k]=d;
        }
    }
}

// Solid angle from the edges. A swap subtracts the pole at the root w of the edge
// seen along q. edge and end are the nodes and the vertices, and w1, swap, z and rfc the
// weights and roots of linepot16. Returns the number of edges without a projected root.
template<class T> __device__ inline int solid_angle(const T *gl,const T *wgl,const T (*edge)[3],const T (*end)[3],const Axes<T>& p,const T *x,
    const T *w1,const T *swap,const Complex<T> *z,const int *rfc,T& omega)
{
    using std::sqrt; using std::fabs; using std::atan2;
    using L=rf8::Limits<T>;
    constexpr T pole=sizeof(T)==8 ? T(1e-7):T(2e-3);
    int failures=0;
    omega=0;
    for(int k=0;k<3;++k) {
        Complex<T> y[8];
        T first[3];
        {
            const T *f=edge[8*k],d[3]={x[0]-f[0],x[1]-f[1],x[2]-f[2]};
            first[0]=dot(d,p.e1); first[1]=dot(d,p.e2); first[2]=dot(d,p.q);
        }
        T plain=0,smooth=0;
        for(int j=0;j<8;++j) {
            const T *v=edge[8*k+j],d[3]={v[0]-x[0],v[1]-x[1],v[2]-x[2]};
            y[j]={dot(d,p.e1),dot(d,p.e2)};
            const T *s=p.slope[8*k+j];
            const T turn=(s[1]*y[j].re-s[0]*y[j].im)/norm2(y[j]);
            smooth+=w1[8*k+j]*dot(d,p.q)*turn;
            plain+=wgl[j]*turn;
        }
        omega-=smooth;
        if(rfc[k]!=4) { omega-=plain; continue; }
        const T a=z[k].re,b=z[k].im;
        const T *v0=end[(k+2)%3],*v1=end[k];
        const T d0[3]={v0[0]-x[0],v0[1]-x[1],v0[2]-x[2]},d1[3]={v1[0]-x[0],v1[1]-x[1],v1[2]-x[2]};
        const Complex<T> end0{dot(d0,p.e1),dot(d0,p.e2)},end1{dot(d1,p.e1),dot(d1,p.e2)};
        const T chord=(end0*conj(end1-end0)).im;
        Complex<T> w{a,chord>0 ? b:-b};
        // Newton's method on the four leading terms, then on all with one more value at the same slope.
        // A distant target can overshoot first and take more than 12 steps.
        const T (*c)[3]=p.plane[k];
        const auto term=[&](int i) { return i ? Complex<T>{c[i][0],c[i][1]}:Complex<T>{c[0][0]-first[0],c[0][1]-first[1]}; };
        bool found=false;
        for(int it=0;it<=20 && !found;++it) {
            const int n=it ? 7:4;
            Complex<T> value=term(n),slope{0,0};
            for(int i=n-1;i>=0;--i) { slope=slope*w+value; value=value*w+term(i); }
            const Complex<T> over=inverse(slope),step=-(value*over);
            w=w+step;
            if(!it) continue;
            value=term(7);
            for(int i=6;i>=0;--i) value=value*w+term(i);
            const Complex<T> last=-(value*over);
            w=w+last;
            found=4*p.bow2[k]*norm2(step)*norm2(last)<=L::step2*w.im*w.im+L::floor2;
        }
        if(!found) ++failures;
        if(!(fabs(w.im)>L::height)) w.im=w.im<0 ? -L::height:L::height;
        Complex<T> zw{c[7][2],0};
        for(int i=6;i>0;--i) { zw=zw*w; zw.re+=c[i][2]; }
        zw=zw*w; zw.re+=c[0][2]-first[2];
        const Complex<T> off{w.re-a,w.im};
        Complex<T> cz=off*off;
        cz.re+=b*b;
        if(norm2(cz)<=pole*b*(pole*b)) {
            // Near the distance root the difference cancels and the slope of R^2 does not.
            Complex<T> sum{0,0};
            for(int h=0;h<3;++h) {
                Complex<T> v{c[7][h],0},d{0,0};
                for(int i=6;i>0;--i) { d=d*w+v; v=v*w; v.re+=c[i][h]; }
                d=d*w+v; v=v*w; v.re+=c[0][h]-first[h];
                sum=sum+v*d;
            }
            cz=zw*zw*off*inverse(sum);
        }
        cz=root(cz);
        if(cz.re*zw.re+cz.im*zw.im<0) cz=-cz;
        Complex<T> poles{0,0};
        for(int j=0;j<8;++j) poles=poles+scale(swap[8*k+j],inverse(Complex<T>{gl[j]-w.re,-w.im}));
        omega+=(cz*poles).im;
        const T sign=cz.re<0 ? T(-1):T(1),r0=sqrt((1+a)*(1+a)+b*b),r1=sqrt((1-a)*(1-a)+b*b);
        const Complex<T> sc=scale(sign,cz);
        Complex<T> p0=scale(-1-a,off)+scale(r0,sc),p1=scale(1-a,off)+scale(r1,sc);
        p0.re+=b*b; p1.re+=b*b;
        Complex<T> turn=p0*conj(p1)*Complex<T>{norm2(w)-1,2*w.im};
        T theta=sign*atan2(turn.im,turn.re);
        turn=end1*conj(end0);
        theta+=atan2(turn.im,turn.re);
        if(turn.re<0 && (turn.im<0)!=(w.im<0)) theta+=w.im<0 ? T(-2*pi):T(2*pi);
        omega-=theta;
    }
    return failures;
}
}
