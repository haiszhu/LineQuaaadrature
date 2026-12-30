#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <arm_neon.h>

// NEON forms the requested inverse powers for eight targets at a time.

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
    const double *, const int *, const double *, const int *, const double *, double *, const int *);

// One block: eight targets (x[8], y[8], z[8]) against nq AoS line nodes.
// Form the displacement before the norm for near-edge targets. With four
// powers k takes 1/R, 1/R^3 and higher takes 1/R^5, 1/R^7. Each call names its
// number of powers, so each gets its own loop without the tests on it.
static inline __attribute__((always_inline)) void inverse_powers(size_t nq, size_t powers, const double *sx,
                                                                 const double *t, double *k, double *higher) {
    float64x2_t tx[4], ty[4], tz[4];
    for (size_t v=0; v<4; ++v) {
        tx[v] = vld1q_f64(t+2*v);
        ty[v] = vld1q_f64(t+8+2*v);
        tz[v] = vld1q_f64(t+16+2*v);
    }
    const float64x2_t one = vdupq_n_f64(1);
    const size_t stride = powers == 4 ? 16 : 8*powers;
    for (size_t q=0; q<nq; ++q, sx+=3, k+=stride) {
        float64x2_t sx0=vdupq_n_f64(sx[0]), sx1=vdupq_n_f64(sx[1]), sx2=vdupq_n_f64(sx[2]);
        for (size_t v=0; v<4; ++v) {
            float64x2_t a=vsubq_f64(sx0,tx[v]), b=vsubq_f64(sx1,ty[v]), c=vsubq_f64(sx2,tz[v]);
            float64x2_t r2=vfmaq_f64(vfmaq_f64(vmulq_f64(a,a),b,b),c,c);
            float64x2_t inv=vdivq_f64(one,vsqrtq_f64(r2));
            vst1q_f64(k+2*v,inv);
            if (powers == 1) continue;
            float64x2_t inv2=vmulq_f64(inv,inv), inv3=vmulq_f64(inv,inv2);
            vst1q_f64(k+8+2*v,inv3);
            if (powers == 3) vst1q_f64(k+16+2*v,vmulq_f64(inv3,inv2));
            if (powers == 4) {
                float64x2_t inv5=vmulq_f64(inv3,inv2);
                vst1q_f64(higher+16*q+2*v,inv5);
                vst1q_f64(higher+16*q+8+2*v,vmulq_f64(inv5,inv2));
            }
        }
    }
}

// x is one target, y holds two AoS line nodes.
static inline float64x2_t radius2(const double *x,const double *y) {
    float64x2x3_t s = vld3q_f64(y);
    float64x2_t a = vsubq_f64(s.val[0],vdupq_n_f64(x[0]));
    float64x2_t b = vsubq_f64(s.val[1],vdupq_n_f64(x[1]));
    float64x2_t c = vsubq_f64(s.val[2],vdupq_n_f64(x[2]));
    return vfmaq_f64(vfmaq_f64(vmulq_f64(a,a),b,b),c,c);
}

// max_power = 1, 3, 5 or 7: the higher powers' w and e are left alone.
static void line3_identity(int64_t n, int64_t m, int64_t stride, const double *sx,
    const double *wt,const double *tx,const int64_t *ids,
    double *w1,double *w3,double *w5,double *e1,double *e3,double *e5,int64_t max_power,
    double *w7,double *e7) {
    for (size_t j=0; j<(size_t)m; ++j) {
        size_t id=ids[j]-1, dst=id*stride;
        const double *x=tx+3*id;
        for (size_t k=0;k<(size_t)n;k+=2) {
            float64x2_t r2=radius2(x,sx+3*k), weight=vld1q_f64(wt+k);
            float64x2_t inv=vdivq_f64(vdupq_n_f64(1),vsqrtq_f64(r2));
            float64x2_t a=vmulq_f64(weight,inv);
            vst1q_f64(e1+dst+k,a);vst1q_f64(w1+dst+k,weight);
            if (max_power<3) continue;
            float64x2_t inv2=vmulq_f64(inv,inv),b=vmulq_f64(a,inv2);
            vst1q_f64(e3+dst+k,b);vst1q_f64(w3+dst+k,weight);
            if (max_power<5) continue;
            float64x2_t c=vmulq_f64(b,inv2);
            vst1q_f64(e5+dst+k,c);vst1q_f64(w5+dst+k,weight);
            if (max_power<7) continue;
            vst1q_f64(e7+dst+k,vmulq_f64(c,inv2));vst1q_f64(w7+dst+k,weight);
        }
    }
}

static void refined_weights(int64_t n,int64_t nq,int64_t m,int64_t stride,const double *sx,
    const double *p,const double *sx0,const double *tx,const int64_t *ids,
    double *w1,double *w3,double *w5,double *e1,double *e3,double *e5,double *work,
    int64_t max_power,double *w7,double *e7) {
    // work: packed targets (24 per block), outputs (3*n*m, 4*n*m with 1/R^7), 128 bytes
    // of alignment slack, then the inverse powers (8*nq per power and block).
    size_t blocks = ((size_t)m+7)/8, kinds = (size_t)(max_power+1)/2;
    size_t first = kinds==4 ? 2 : kinds;
    const int project16 = n==16 && kinds==1;
    double *packed=work,*out=packed+24*blocks;
    double *powers=(double *)(((uintptr_t)(out+(kinds==4 ? 4 : 3)*(size_t)n*m)+127) & ~(uintptr_t)127);
    double *higher=powers+16*blocks*(size_t)nq;
    for (size_t j=0; j<blocks; ++j) {
        size_t begin = j*8;
        size_t count = (size_t)m-begin < 8 ? (size_t)m-begin : 8;
        const double *x = tx+3*(ids[begin]-1);
        for (size_t k=0; k<8; ++k) {
            if (k<count) x = tx+3*(ids[begin+k]-1);
            packed[24*j+k] = x[0];
            packed[24*j+8+k] = x[1];
            packed[24*j+16+k] = x[2];
        }
        double *block = project16 ? powers : powers+8*first*j*(size_t)nq;
        if (kinds == 1) inverse_powers((size_t)nq,1,sx,packed+24*j,block,0);
        else if (kinds == 2) inverse_powers((size_t)nq,2,sx,packed+24*j,block,0);
        else if (kinds == 3) inverse_powers((size_t)nq,3,sx,packed+24*j,block,0);
        else inverse_powers((size_t)nq,4,sx,packed+24*j,block,higher+16*j*(size_t)nq);
        if (!project16) continue;

        // Project w*P against this block of 1/R before reusing its storage.
        // Two 12 x 4 tiles and one 4 x 8 tile keep at most 24 vector sums live.
        #pragma clang loop unroll(full)
        for (int tile=0; tile<3; ++tile) {
            const int row=tile==2 ? 12 : 0, col=tile==1 ? 4 : 0;
            const int pairs=tile==2 ? 2 : 6, cols=tile==2 ? 8 : 4;
            float64x2_t sum[6][8] = {0};
            #pragma clang loop unroll(disable)
            for (size_t q=0; q<(size_t)nq; ++q) {
                float64x2_t a[6];
                for (int i=0; i<pairs; ++i) a[i]=vld1q_f64(p+16*q+row+2*i);
                for (int t=0; t<cols; t+=2) {
                    float64x2_t b=vld1q_f64(block+8*q+col+t);
                    for (int i=0; i<pairs; ++i) {
                        sum[i][t]=vfmaq_laneq_f64(sum[i][t],a[i],b,0);
                        sum[i][t+1]=vfmaq_laneq_f64(sum[i][t+1],a[i],b,1);
                    }
                }
            }
            for (int t=0; t<cols && col+t<(int)count; ++t) {
                double *y=out+16*(begin+col+t)+row;
                for (int i=0; i<pairs; ++i) vst1q_f64(y+2*i,sum[i][t]);
            }
        }
    }
    // The sums through dgemm, a block of eight targets at a time: w*P (n by nq)
    // times the block's inverse powers, which hold the nodes along their rows and
    // one column per power and target. Lanes past the last target repeat it.
    const double one=1, zero=0;
    const int rows=(int)n, nodes=(int)nq, columns=8*(int)first;
    double sums[24*24];
    const double *k=powers;
    double *o=out;
    const size_t passes=project16 ? 0 : kinds==4 ? 2 : 1;
    for (size_t pass=0; pass<passes; ++pass, o+=2*(size_t)n*m)
        for (size_t begin=0; begin<(size_t)m; begin+=8, k+=(size_t)columns*nq) {
            size_t count = (size_t)m-begin < 8 ? (size_t)m-begin : 8;
            dgemm_("N","T",&rows,&columns,&nodes,&one,p,&rows,k,&columns,&zero,sums,&rows);
            for (size_t power=0; power<first; ++power)
                memcpy(o+power*(size_t)n*m+begin*n, sums+8*power*n, count*n*sizeof(double));
        }
    for (size_t j=0;j<(size_t)m;++j) {
        size_t id=ids[j]-1,dst=id*stride;
        const double *x=tx+3*id;
        const double *y=out+j*n;
        for (size_t k=0;k<(size_t)n;k+=2) {
            float64x2_t a=vld1q_f64(y+k);
            float64x2_t r2=radius2(x,sx0+3*k),r=vsqrtq_f64(r2);
            vst1q_f64(e1+dst+k,a);vst1q_f64(w1+dst+k,vmulq_f64(a,r));
            if (max_power<3) continue;
            float64x2_t b=vld1q_f64(y+k+n*m),r3=vmulq_f64(r,r2);
            vst1q_f64(e3+dst+k,b);vst1q_f64(w3+dst+k,vmulq_f64(b,r3));
            if (max_power<5) continue;
            float64x2_t c=vld1q_f64(y+k+2*n*m),r5=vmulq_f64(r3,r2);
            vst1q_f64(e5+dst+k,c);vst1q_f64(w5+dst+k,vmulq_f64(c,r5));
            if (max_power<7) continue;
            float64x2_t d=vld1q_f64(y+k+3*n*m);
            vst1q_f64(e7+dst+k,d);vst1q_f64(w7+dst+k,vmulq_f64(d,vmulq_f64(r5,r2)));
        }
    }
}

int linepot16_uniform_r64(int64_t n,int64_t nref,int64_t m,int64_t stride,const double *sx,
    const double *wt,const double *p,const double *sx0,const double *tx,const int64_t *ids,int64_t max_power,
    double *w1,double *w3,double *w5,double *e1,double *e3,double *e5,double *work,
    double *w7,double *e7) {
    if ((n!=16 && n!=24) || nref<1 || nref%8) return 1;
    if (p) refined_weights(n,nref,m,stride,sx,p,sx0,tx,ids,w1,w3,w5,e1,e3,e5,work,max_power,w7,e7);
    else line3_identity(n,m,stride,sx0,wt,tx,ids,w1,w3,w5,e1,e3,e5,max_power,w7,e7);
    return 0;
}
