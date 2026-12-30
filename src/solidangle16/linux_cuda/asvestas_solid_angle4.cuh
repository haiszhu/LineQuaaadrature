// Order 4: the solid angle of a patch from its three edges, for device code. The CPU has it in asvestas_solid_angle.f90.
//
// With the target's gauge along e3 the edge is gamma = X+iY at height Z, and adds
//   -int Im(gamma'/gamma) (1+Z/R) dt.
#pragma once
#include "../../linepot16/linux_cuda/line3_weights4.cuh"

namespace sa4 {
using rf4::Complex; using rf4::V3; using rf4::ng; using rf4::operator*;
constexpr double pi=3.141592653589793238462643383279502884;

// The argument of a, as quarter turns and the rest: a sum of these has the error of its small parts only.
template<class T> __device__ inline T whole_angle(Complex<T> a,T sign,int& quarters)
{
    using std::fabs; using std::atan;
    int n=0;
    if(fabs(a.im)>fabs(a.re)) { n=a.im>0 ? 1:-1; a=a.im>0 ? Complex<T>{a.im,-a.re}:Complex<T>{-a.im,a.re}; }
    else if(a.re<0) { n=a.im<0 ? -2:2; a=-a; }
    quarters+=sign<0 ? -n:n;
    return sign*atan(a.im/a.re);
}

// (1+Z/R) times the angle from the end of the edge's polynomial to its vertex, both less the target
template<class T> __device__ inline T to_vertex(V3<T> r,Complex<T> end)
{
    using std::sqrt; using std::atan2;
    const T distance=sqrt(dot(r,r)),size2=r.x*r.x+r.y*r.y;
    const Complex<T> a=(size2>0 ? Complex<T>{r.x,r.y}:Complex<T>{T(.6),T(.8)})*conj(end);   // any direction, the same for both of its edges
    return atan2(a.im,a.re)*(r.z<0 ? size2/(distance*(distance-r.z)):r.z>0 ? 1+r.z/distance:T(1));
}

// The part of an edge at level 4, less quarters times pi/2. The first term is the change of arg gamma between the ends of the edge's
// polynomial, and to_vertex has the way from there to the vertices first and last. The second has the poles w and conj(w) of the
// projected root gamma(w) = 0. With H = R^2/|t-z|^2, G = Z/sqrt(H) and c = G(w) it gives
//   -sum lambda (G Im(gamma'/gamma) - Im(c/(t-w))) - Im(c J),   J = int dt/((t-w)|t-z|),
// where c J is the change of log((P+c|t-z|)/(t-w)), P = (w-a)(t-a)+b^2 and z = a+ib. t and the roots here are less t0.
//
// Next to w both terms of a node are large. With gamma = (t-w) Q they are
//   G Im(Q'/Q) + Im((G-G(w))/(t-w)),
// and the divided differences of the polynomials Z and H have no difference of close numbers.
template<class T> __device__ inline T swapped_angle(const V3<T> *c,const ssq4::Swap<T>& n,T t0,Complex<T> z,V3<T> first,V3<T> last,int& quarters)
{
    using std::sqrt; using std::fabs;
    constexpr int D=ng-1;
    const T a=z.re,b=z.im,x=last.x-first.x,y=last.y-first.y;
    const auto plane=[](V3<T> v) { return Complex<T>{v.x,v.y}; };
    // On the side of the chord on which the target lies, w starts at z or conj(z).
    Complex<T> w{a,first.y*x-first.x*y>0 ? -b:b};
    for(int it=0;it<(sizeof(T)==8 ? 6:5);++it) {
        V3<Complex<T>> d;
        const V3<Complex<T>> p=rf4::edge_at(c,w,d);
        const Complex<T> f{p.x.re-p.y.im,p.x.im+p.y.re},df{d.x.re-d.y.im,d.x.im+d.y.re};
        w=w-f*rf8::inverse(df);
    }
    if(fabs(w.im)<T(1e-12)) w.im=w.im<0 ? T(-1e-12):T(1e-12);      // right above a straight edge both sides give the same angle

    T quotient[2*D+1],sum=0;
    Complex<T> hw{0,0},zw{c[D].z,0};
    quotient[2*D-1]=quotient[2*D]=0;
    for(int k=2*D-2;k>=0;--k) {
        T f=0;
        for(int i=k+2>D ? k+2-D:0;i<=(k+2<D ? k+2:D);++i) f+=dot(c[i],c[k+2-i]);
        quotient[k]=f+2*a*quotient[k+1]-(a*a+b*b)*quotient[k+2];
        hw=hw*w; hw.re+=quotient[k];
    }
    for(int k=D-1;k>=0;--k) { zw=zw*w; zw.re+=c[k].z; }
    const Complex<T> root=rf8::root(hw),cz=zw*rf8::inverse(root);
    for(int i=0;i<ng;++i) {
        const T t=n.tau[i],s=sqrt(n.h[i]),g=n.r[i].z/s;
        const Complex<T> delta{t-w.re,-w.im};
        const T d2=norm2(delta);
        if(d2>T(.1)) {
            V3<T> d;
            const V3<T> r=rf4::edge_at(c,t,d);
            sum-=n.lambda[i]*((d.y*r.x-d.x*r.y)/(r.x*r.x+r.y*r.y)*g-(cz*conj(delta)).im/d2);
            continue;
        }
        Complex<T> q{0,0},value{0,0},dq{0,0},dz{0,0},p{c[D].z,0},dh{0,0},v{quotient[2*D-2],0};
        for(int k=D-1;k>=0;--k) {
            q=q*w+plane(c[k+1]);
            dq=t*dq+value;
            value=t*value+q;
            dz=t*dz+p;
            p=p*w; p.re+=c[k].z;
        }
        for(int k=2*D-3;k>=0;--k) { dh=t*dh+v; v=v*w; v.re+=quotient[k]; }
        dz=(1/s)*(dz-zw*dh*rf8::inverse(root*(root+Complex<T>{s,0})));
        sum-=n.lambda[i]*(g*(dq*rf8::inverse(value)).im+dz.im);
    }

    const T s=cz.re<0 ? -1:1,u1=(1+t0)+a,u2=(1-t0)-a,r1=sqrt(u1*u1+b*b),r2=sqrt(u2*u2+b*b);
    const Complex<T> d{w.re-a,w.im},real{b*b,0},p1=-u1*d+real+(s*r1)*cz,p2=u2*d+real+(s*r2)*cz;
    const Complex<T> to1{-((t0-1)+w.re),-w.im},to0{-((t0+1)+w.re),-w.im};    // 1-w and -1-w
    T theta=whole_angle(p1*conj(p2)*(to1*conj(to0)),s,quarters);
    // The polynomial misses the vertices, and its ends belong to w: above a vertex their angle cancels that of w. The way from there
    // to the vertex is added with its own 1+Z/R, so that the patches still close.
    Complex<T> q{0,0},end1{0,0},end0{0,0};
    for(int k=D-1;k>=0;--k) {
        q=q*w+plane(c[k+1]);
        end1=(1-t0)*end1+q;
        end0=(-1-t0)*end0+q;
    }
    const Complex<T> turn=to1*conj(to0)*(end1*conj(end0));
    sum-=to_vertex(last,to1*end1)-to_vertex(first,to0*end0);
    theta+=whole_angle(turn,T(1),quarters);
    if(turn.re<0 && (turn.im<0)!=(w.im<0)) quarters+=w.im<0 ? -4:4;
    // The angle jumps by 4 pi right under an edge, where the face beyond a right angle has its targets. They take the outer side
    // whatever the rounding.
    if(turn.re<0 && s>0 && w.im>0 && w.im<T(1e-5)*b) quarters-=8;
    return sum-theta;
}

// The angle of the three edges. vertex has the ends of the edges, 3->1, 1->2 and 2->3, and sign is that of ssq_weights.
template<class T> __device__ inline T solid_angle(const line4::Tables<T>& t,const double (*edge)[ng][3],const double (*vertex)[3],double sign,
    const double *x,const line4::Weights<T>& e)
{
    using std::sqrt;
    T sum=0;
    int quarters=0;
    for(int k=0;k<3;++k) {
        V3<T> c[ng],d;
        rf4::recenter(edge[k],x,e.t0[k],c);
        if(e.level[k]<4) {
            for(int j=line4::first_node(e.level[k]);j<line4::first_node(e.level[k]+1);++j) {
                const V3<T> r=rf4::edge_at(c,t.panel[j][0],d);
                const T distance=sqrt(dot(r,r));
                // (1+Z/R)/|gamma|^2, for Z < 0 without the difference
                const T above=r.z<0 ? 1/(distance-r.z):(distance+r.z)/(r.x*r.x+r.y*r.y);
                sum-=(d.y*r.x-d.x*r.y)*(t.panel[j][1]/distance)*above;
            }
            continue;
        }
        ssq4::Swap<T> n;
        ssq4::swap_moments(t.gl,t.leg,c,e.t0[k],e.z[k],n);
        const double *a=vertex[(k+2)%3],*b=vertex[k];
        sum+=swapped_angle(c,n,e.t0[k],e.z[k],{T(a[0]-x[0]),T(a[1]-x[1]),T(a[2]-x[2])},{T(b[0]-x[0]),T(b[1]-x[1]),T(b[2]-x[2])},quarters);
    }
    return T(sign)*(sum-quarters*T(pi/2));
}
}
