#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <type_traits>

namespace sa16 {
template<class T> struct Complex {
    T x,y;
    friend __device__ Complex operator+(Complex a,Complex b) { return {a.x+b.x,a.y+b.y}; }
    friend __device__ Complex operator-(Complex a,Complex b) { return {a.x-b.x,a.y-b.y}; }
    friend __device__ Complex operator*(Complex a,Complex b) { return {a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x}; }
    friend __device__ Complex operator*(T k,Complex z) { return {k*z.x,k*z.y}; }
    friend __device__ Complex conj(Complex z) { return {z.x,-z.y}; }
    friend __device__ T norm2(Complex z) { return z.x*z.x+z.y*z.y; }
    friend __device__ Complex operator/(Complex a,Complex b) {
        if (fabs(b.x)>=fabs(b.y)) {
            T r=b.y/b.x, den=b.x+b.y*r;
            return {(a.x+a.y*r)/den,(a.y-a.x*r)/den};
        }
        T r=b.x/b.y, den=b.y+b.x*r;
        return {(a.x*r+a.y)/den,(a.y*r-a.x)/den};
    }
};

template<class T> struct Moments {
    using Z=Complex<T>;

    static __device__ inline Z csqrt(Z x) {
        T t=sqrt(T(0.5)*(hypot(x.x,x.y)+fabs(x.x)));
        if (t==0) return {0,0};
        if (x.x>=0) return {t,x.y/(2*t)};
        return {fabs(x.y)/(2*t),copysign(t,x.y)};
    }

    // Primitive needed for the first two dual-root moments. With s=t-a,
    // u=s/(sqrt(s^2+b^2)+b), v=1/(b+c*u), the primitive is a series in
    // deltaSquared*v^2 when the two complex roots are close.
    static __device__ inline Z series(Z v,Z x) {
        // |x| < 0.04. Bound the omitted tail below the precision of T.
        constexpr int terms=std::is_same_v<T,float> ? 6 : 12;
        Z sum{T(1)/(2*terms+1),0};
        #pragma unroll
        for (int k=terms-1;k>=0;--k) sum=Z{T(1)/(2*k+1),0}+x*sum;
        return v*sum;
    }
    static __device__ inline Z arg(T s,T r,T b,Z c,Z delta) {
        Z t=Z{s,0}-c, u=Z{b*b,0}+s*c, v=r*delta;
        if (u.x*v.x+u.y*v.y>=0) return t/(u+v);
        return (v-u)/((b*b)*t);
    }

    // The forward recurrence loses accuracy far from the interval and a
    // real projected root cannot supply the imaginary seed. For those cases
    // integrate the two moment families on distance-limited GL panels.
    // Each panel is at most half the distance to the closer pole at its start.
    template<int N>
    static __device__ __noinline__ bool panel_moments(Z z,Z w,const T *gl,const T *wgl,
                                             T *i1,T *i12) {
        if ((z.y==0 && fabs(z.x)<=1) || (w.y==0 && fabs(w.x)<=1)) return false;
        for (int j=0;j<N;++j) i1[j]=i12[j]=0;
        T left=-1;
        for (int panel=0;panel<512 && left<1;++panel) {
            T d=fmin(hypot(left-z.x,z.y),hypot(left-w.x,w.y));
            T right=fmin(left+T(0.5)*d,T(1));
            if (!(right>left)) return false;
            T half=T(0.5)*(right-left);
            for (int k=0;k<N;++k) {
                T node=left+half*(1+gl[k]);
                T a=half*wgl[k]/hypot(node-z.x,z.y);
                T b=a/norm2(Z{node-w.x,w.y});
                T last=0,cur=1;
                #pragma unroll
                for (int j=0;j<N;++j) {
                    i1[j]+=a*cur;
                    i12[j]+=b*cur;
                    T next=((2*j+1)*node*cur-j*last)/(j+1);
                    last=cur;
                    cur=next;
                }
            }
            left=right;
        }
        return left==1 && isfinite(i1[0]) && isfinite(i12[0]);
    }

    // z=(a,b) is the distance root and w=(p,q) the projected root.
    // Only positive widths enter the moments. Keep the signed root for phase.
    template<int N>
    static __device__ bool moments(Z z,Z w,const T *gl,const T *wgl,T (&i1)[N],T (&i12)[N]) {
        const T a=z.x,b=fabs(z.y),p=w.x,q=fabs(w.y);
        if (b<T(1.e-7) || q<T(1.e-7) || norm2(z)>T(1.5625) || norm2(w)>T(1.5625))
            return panel_moments<N>(z,w,gl,wgl,i1,i12);
        const T sl=-1-a,sr=1-a,rl=hypot(sl,b),rr=hypot(sr,b);
        // The growing solution of the Legendre recurrence dominates for
        // distant poles. Bound both focal distance sums before recursing.
        if (rl+rr>T(2.12) || hypot(1-p,q)+hypot(1+p,q)>T(2.12))
            return panel_moments<N>(z,w,gl,wgl,i1,i12);
        T near=1-fabs(a);
        T den=near>0 ? b*b/(fmin(rl,rr)+near) : fmin(rl,rr)-near;
        if (!(den>0)) return false;
        i1[0]=log((1+fabs(a)+fmax(rl,rr))/den);
        Z c{p-a,q}, d2=Z{p-a,q-b}*Z{p-a,q+b};
        Z vl=Z{1,0}/(Z{b,0}+(sl/(rl+b))*c);
        Z vr=Z{1,0}/(Z{b,0}+(sr/(rr+b))*c);
        Z xl=d2*vl*vl, xr=d2*vr*vr;
        Z j;
        if (fmax(norm2(xl),norm2(xr))<T(0.0016)) {
            j=T(2)*(series(vl,xl)-series(vr,xr));
        } else if (fabs(a)>1) {
            return panel_moments<N>(z,w,gl,wgl,i1,i12);
        } else {
            Z delta=csqrt(d2);
            Z x=arg(sr,rr,b,c,delta)/arg(sl,rl,b,c,delta);
            j=Z{T(0.5)*log(norm2(x)),atan2(x.y,x.x)}/delta;
        }
        // With r=|t-z|, H_k=int P_k/r, D_k=int P'_k/r and
        // F_k=int P_k/((t-w) r), the desired moments are H_k and Im(F_k)/q.
        // Integrate (r P_k)' and use D_{k+1}=D_{k-1}+(2k+1)H_k.
        // Applying the Legendre recurrence to F uses t/(t-w)=1+w/(t-w).
        T last=0,cur=i1[0],d0=0,d1=0;
        Z pole=j,prev{};
        #pragma unroll
        for (int k=0;k<N;++k) {
            i1[k]=cur;
            i12[k]=pole.y/q;
            T end=k%2 ? rr+rl : rr-rl;
            T rhs=end+(2*k+1)*a*cur+2*a*d0-(1+norm2(z))*d1;
            T next=((2*k+1)*rhs+k*k*last)/((k+1)*(k+1));
            Z following=(T(1)/(k+1))*((T(2)*k+1)*(Z{p,q}*pole+Z{cur,0})-T(k)*prev);
            T dn=(2*k+1)*cur+d0;
            d0=d1; d1=dn;
            last=cur; cur=next;
            prev=pole; pole=following;
        }
        return isfinite(i12[N-1]) && isfinite(i1[N-1]);
    }
};
} // namespace sa16
