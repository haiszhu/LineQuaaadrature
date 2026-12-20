#include <arm_neon.h>

// GL16 edge weights. Evaluate two adjacent nodes together, but add their
// contributions to the patch accumulators in the original node order.
static inline double dlpnn_add_nodes(double sum,float64x2_t pair) {
    return (sum+pair[0])+pair[1];
}

static inline void dlpnn_cross(const float64x2_t *x,const float64x2_t *y,float64x2_t *z) {
    z[0]=x[1]*y[2]-x[2]*y[1];
    z[1]=x[2]*y[0]-x[0]*y[2];
    z[2]=x[0]*y[1]-x[1]*y[0];
}

void linepot16_dlpnn_nodal_r64(const double *r,const double *d,const double *r2,int swap,
        const double *w1,const double *w3,const double *w5,const double *w7,
        double *restrict la,double *restrict mu,double *restrict grad,double *restrict hess) {
    const float64x2_t zero=vdupq_n_f64(0.0);
    const int row[6]={0,0,0,1,1,2},col[6]={0,1,2,1,2,2};
    #pragma clang loop unroll(disable)
    for(int k=0;k<16;k+=2) {
        const float64x2x3_t pos=vld3q_f64(r+3*k),tangent=vld3q_f64(d+3*k);
        const float64x2_t *x=pos.val,*v=tangent.val;
        const float64x2_t inv=vdivq_f64(vdupq_n_f64(1.0),vld1q_f64(r2+k));
        const float64x2_t q=vsqrtq_f64(inv),c1=vld1q_f64(w1+k)*q;
        float64x2_t c3,c5,c7;
        if(swap) {
            // Both the complex and real-limit remainders use only w1.
            c3=c1*inv;
            c5=c3*inv;
            c7=c5*inv;
        } else {
            const float64x2_t inv2=inv*inv;
            c3=vld1q_f64(w3+k)*q*inv;
            c5=vld1q_f64(w5+k)*q*inv2;
            c7=vld1q_f64(w7+k)*q*(inv2*inv);
        }
        const float64x2_t rd=(x[0]*v[0]+x[1]*v[1])+x[2]*v[2];
        float64x2_t cross[3],b[3],bi[3][3],out[30];
        dlpnn_cross(x,v,cross);
        dlpnn_cross(x,cross,b);
        #pragma clang loop unroll(full)
        for(int u=0;u<3;u++) {
            la[u]=dlpnn_add_nodes(la[u],c1*v[u]);
            out[u]=c3*b[u];
            grad[u]=dlpnn_add_nodes(grad[u],c3*cross[u]);
        }
        #pragma clang loop unroll(full)
        for(int i=0;i<3;i++) {
            #pragma clang loop unroll(full)
            for(int u=0;u<3;u++) {
                const int idx=u+3*(1+i);
                bi[i][u]=((u==i?-rd:zero)-x[u]*v[i])+2.0*x[i]*v[u];
                la[idx]=dlpnn_add_nodes(la[idx],c3*x[i]*v[u]);
                out[idx]=c3*bi[i][u]+3.0*c5*x[i]*b[u];
                const float64x2_t t=i==u?zero:(i==(u+1)%3?v[(u+2)%3]:-v[(u+1)%3]);
                const float64x2_t p=3.0*c5*x[i]*cross[u],z=c3*t;
                hess[u+3*i]=(((hess[u+3*i]+p[0])-z[0])+p[1])-z[1];
            }
        }
        #pragma clang loop unroll(full)
        for(int l=0;l<6;l++) {
            const int i=row[l],j=col[l];
            const float64x2_t linear=3.0*c5*x[i]*x[j]-(i==j?c3:zero);
            const float64x2_t term=15.0*c7*x[i]*x[j];
            #pragma clang loop unroll(full)
            for(int u=0;u<3;u++) {
                const int idx=u+3*(4+l);
                const float64x2_t bij=(i==u?v[j]:zero)+(j==u?v[i]:zero)-(i==j?2.0*v[u]:zero);
                la[idx]=dlpnn_add_nodes(la[idx],linear*v[u]);
                out[idx]=c3*bij+3.0*c5*(x[i]*bi[j][u]+x[j]*bi[i][u]-(i==j?b[u]:zero))+term*b[u];
            }
        }
        // mu(3,0:9,16) stores the 30 entries of each node consecutively.
        #pragma clang loop unroll(full)
        for(int i=0;i<30;i+=2) {
            vst1q_f64(mu+k*30+i,vzip1q_f64(out[i],out[i+1]));
            vst1q_f64(mu+(k+1)*30+i,vzip2q_f64(out[i],out[i+1]));
        }
    }
}

// The two lanes hold the real and imaginary parts of a GL16 coefficient.
static inline void dlpnn_diff16(const double *dgl,const double *restrict x,
        double *restrict dy,double scale) {
    for(int j=0;j<16;j+=4) {
        float64x2_t y[4]={0};
        #pragma clang loop unroll_count(4)
        for(int k=0;k<16;k++) {
            const float64x2_t u=vld1q_f64(x+2*k);
            #pragma clang loop unroll(full)
            for(int c=0;c<4;c++)
                y[c]+=u*dgl[16*(j+c)+k];
        }
        for(int c=0;c<4;c++)
            vst1q_f64(dy+2*(j+c),scale*y[c]);
    }
}

void linepot16_dlpnn_derivatives_r64(const double *dgl,const double _Complex *ell,
        double _Complex *de,double _Complex *d2e) {
    // Form both Taylor coefficients before Fortran corrects the anchor.
    dlpnn_diff16(dgl,(const double *)ell,(double *)de,1.0);
    dlpnn_diff16(dgl,(const double *)de,(double *)d2e,0.5);
}

// coeff(3,6,3) contains the multipliers of ell, de, d2e in that order.
// Add only the imaginary part of each product to Hessian slots 4:9.
void linepot16_dlpnn_hessian_r64(const double _Complex *coeff,const double _Complex *ell,
        const double _Complex *de,const double _Complex *d2e,double *restrict mu) {
    const double *a=(const double *)coeff;
    for(int i=0;i<18;i+=6) {
        float64x2x2_t f[3],g[3],h[3];
        #pragma clang loop unroll(full)
        for(int c=0;c<3;c++) {
            f[c]=vld2q_f64(a+2*i+4*c);
            g[c]=vld2q_f64(a+36+2*i+4*c);
            h[c]=vld2q_f64(a+72+2*i+4*c);
        }
        for(int k=0;k<16;k++) {
            const float64x2_t l=vld1q_f64((const double *)(ell+k));
            const float64x2_t d=vld1q_f64((const double *)(de+k));
            const float64x2_t q=vld1q_f64((const double *)(d2e+k));
            double *p=mu+30*k+12+i;
            #pragma clang loop unroll(full)
            for(int c=0;c<3;c++) {
                const float64x2_t z0=f[c].val[1]*l[0]+f[c].val[0]*l[1];
                const float64x2_t z1=g[c].val[1]*d[0]+g[c].val[0]*d[1];
                const float64x2_t z2=h[c].val[1]*q[0]+h[c].val[0]*q[1];
                vst1q_f64(p+2*c,vld1q_f64(p+2*c)+((z0+z1)+z2));
            }
        }
    }
}
