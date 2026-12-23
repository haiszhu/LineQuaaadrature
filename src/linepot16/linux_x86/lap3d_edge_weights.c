#include <immintrin.h>

typedef __m256d vec;

// Four GL16 nodes per vector. Accumulate in node order, including both
// terms of the solid-angle Hessian at each node.
static inline double add_nodes(double s,vec x) {
    return (((s+x[0])+x[1])+x[2])+x[3];
}

static inline void cross(const vec *x,const vec *y,vec *z) {
    z[0]=x[1]*y[2]-x[2]*y[1];
    z[1]=x[2]*y[0]-x[0]*y[2];
    z[2]=x[0]*y[1]-x[1]*y[0];
}

// Transpose xyz directly into mu(3,0:9,16). Each node has a stride of 30.
static inline void store_nodes(double *p,const vec w[3]) {
    const vec lo=_mm256_unpacklo_pd(w[0],w[1]),hi=_mm256_unpackhi_pd(w[0],w[1]);
    const vec z=w[2],odd=_mm256_permute_pd(z,5);
    const __m256i mask=_mm256_setr_epi64x(-1,-1,-1,0);
    _mm256_maskstore_pd(p,   mask,_mm256_permute2f128_pd(lo,z,  0x20));
    _mm256_maskstore_pd(p+30,mask,_mm256_permute2f128_pd(hi,odd,0x20));
    _mm256_maskstore_pd(p+60,mask,_mm256_permute2f128_pd(lo,z,  0x31));
    _mm256_maskstore_pd(p+90,mask,_mm256_permute2f128_pd(hi,odd,0x31));
}

void linepot16_dlpnn_nodal_r64(const double *r,const double *d,const double *r2,int swap,
        const double *w1,const double *w3,const double *w5,const double *w7,
        double *restrict la,double *restrict mu,double *restrict grad,double *restrict hess) {
    const vec zero={0};
    const int row[6]={0,0,0,1,1,2},col[6]={0,1,2,1,2,2};
    for(int k=0;k<16;k+=4) {
        vec x[3],v[3];
        for(int u=0;u<3;u++) {
            const double *p=r+3*k+u,*t=d+3*k+u;
            x[u]=_mm256_setr_pd(p[0],p[3],p[6],p[9]);
            v[u]=_mm256_setr_pd(t[0],t[3],t[6],t[9]);
        }
        const vec inv=1.0/_mm256_loadu_pd(r2+k);
        const vec q=_mm256_sqrt_pd(inv),c1=_mm256_loadu_pd(w1+k)*q;
        vec c3,c5,c7;
        if(swap) {
            // Both the complex and real exterior remainders use only w1.
            c3=c1*inv;
            c5=c3*inv;
            c7=c5*inv;
        } else {
            const vec inv2=inv*inv;
            c3=_mm256_loadu_pd(w3+k)*q*inv;
            c5=_mm256_loadu_pd(w5+k)*q*inv2;
            c7=_mm256_loadu_pd(w7+k)*q*(inv2*inv);
        }
        const vec rd=(x[0]*v[0]+x[1]*v[1])+x[2]*v[2];
        vec c[3],b[3],bi[3][3],out[3];
        cross(x,v,c);
        cross(x,c,b);
        #pragma GCC unroll 3
        for(int u=0;u<3;u++) {
            la[u]=add_nodes(la[u],c1*v[u]);
            out[u]=c3*b[u];
            grad[u]=add_nodes(grad[u],c3*c[u]);
        }
        store_nodes(mu+30*k,out);
        for(int i=0;i<3;i++) {
            #pragma GCC unroll 3
            for(int u=0;u<3;u++) {
                const int idx=u+3*(1+i);
                bi[i][u]=((u==i?-rd:zero)-x[u]*v[i])+2.0*x[i]*v[u];
                la[idx]=add_nodes(la[idx],c3*x[i]*v[u]);
                out[u]=c3*bi[i][u]+3.0*c5*x[i]*b[u];
                const vec t=i==u?zero:(i==(u+1)%3?v[(u+2)%3]:-v[(u+1)%3]);
                const vec p=3.0*c5*x[i]*c[u],z=c3*t;
                double sum=hess[u+3*i];
                for(int lane=0;lane<4;lane++) sum=(sum+p[lane])-z[lane];
                hess[u+3*i]=sum;
            }
            store_nodes(mu+30*k+3*(1+i),out);
        }
        #pragma GCC unroll 6
        for(int l=0;l<6;l++) {
            const int i=row[l],j=col[l];
            const vec linear=3.0*c5*x[i]*x[j]-(i==j?c3:zero);
            const vec term=15.0*c7*x[i]*x[j];
            #pragma GCC unroll 3
            for(int u=0;u<3;u++) {
                const int idx=u+3*(4+l);
                const vec bij=(i==u?v[j]:zero)+(j==u?v[i]:zero)-2.0*(i==j?v[u]:zero);
                la[idx]=add_nodes(la[idx],linear*v[u]);
                out[u]=c3*bij+3.0*c5*(x[i]*bi[j][u]+x[j]*bi[i][u]-(i==j?b[u]:zero))+term*b[u];
            }
            store_nodes(mu+30*k+3*(4+l),out);
        }
    }
}

// Two complex outputs per vector. Keep the 16-term dot products in GL order.
static inline void diff16(const double *dgl,const double *x,double *dy,double scale) {
    for(int j=0;j<16;j+=8) {
        vec y[4]={0};
        for(int k=0;k<16;k++) {
            const vec u=_mm256_broadcast_pd((const __m128d *)(x+2*k));
            #pragma GCC unroll 4
            for(int i=0;i<4;i++) {
                const double *p=dgl+16*(j+2*i)+k;
                y[i]+=u*_mm256_setr_pd(p[0],p[0],p[16],p[16]);
            }
        }
        for(int i=0;i<4;i++) _mm256_storeu_pd(dy+2*j+4*i,scale*y[i]);
    }
}

void linepot16_dlpnn_derivatives_r64(const double *dgl,const double _Complex *ell,
        double _Complex *de,double _Complex *d2e) {
    diff16(dgl,(const double *)ell,(double *)de,1.0);
    diff16(dgl,(const double *)de,(double *)d2e,0.5);
}

// Imaginary parts of coeff(3,6,3) times the three Taylor coefficients.
void linepot16_dlpnn_hessian_r64(const double _Complex *coeff,const double _Complex *ell,
        const double _Complex *de,const double _Complex *d2e,double *restrict mu) {
    const double *a=(const double *)coeff;
    // Four Hessian entries per vector, then two at the end of each node.
    for(int i=0;i<18;i+=4) {
        vec re[3],im[3];
        for(int c=0;c<3;c++) {
            const double *p=a+2*i+36*c;
            const vec x=_mm256_loadu_pd(p),y=i<16?_mm256_loadu_pd(p+4):_mm256_setzero_pd();
            re[c]=_mm256_permute4x64_pd(_mm256_unpacklo_pd(x,y),0xd8);
            im[c]=_mm256_permute4x64_pd(_mm256_unpackhi_pd(x,y),0xd8);
        }
        for(int k=0;k<16;k++) {
            const double *l=(const double *)(ell+k),*d=(const double *)(de+k),*q=(const double *)(d2e+k);
            double *p=mu+30*k+12+i;
            const vec z0=im[0]*l[0]+re[0]*l[1];
            const vec z1=im[1]*d[0]+re[1]*d[1];
            const vec z2=im[2]*q[0]+re[2]*q[1];
            const vec z=(z0+z1)+z2;
            if(i<16) _mm256_storeu_pd(p,_mm256_loadu_pd(p)+z);
            else _mm_storeu_pd(p,_mm_loadu_pd(p)+_mm256_castpd256_pd128(z));
        }
    }
}
