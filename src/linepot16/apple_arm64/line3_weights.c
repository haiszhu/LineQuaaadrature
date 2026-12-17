#include <arm_acle.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/sysctl.h>
#include <arm_neon.h>
#include <arm_sme.h>

// The normal C entry packs targets and owns output placement. Clang handles the SME ABI.
// Streaming-mode vector arithmetic is slow next to NEON on Apple SME (FP64 multiply,
// square root and divide run at a quarter to a half of NEON element throughput), so
// NEON forms the inverse powers for a whole batch first. SME then only accumulates
// them against w*P. Handing the powers over block by block is slower: SME would read
// lines the core has just written and that still sit dirty in its L1.
// Without SME (the Makefile's RRQ_ENABLE_SME=0, the default, or a CPU without FP64
// SME2) dgemm accumulates the same NEON inverse powers.

#ifndef RRQ_ENABLE_SME
#define RRQ_ENABLE_SME 0
#endif

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
    const double *, const int *, const double *, const int *, const double *, double *, const int *);

extern void linepot16_accumulate16(size_t, size_t, const double *, const double *,
    double *, double *, double *, size_t) __arm_streaming __arm_inout("za");
extern void linepot16_accumulate24(size_t, size_t, const double *, const double *,
    double *, double *, double *, size_t) __arm_streaming __arm_inout("za");

__attribute__((target("cpu=apple-m4")))
static size_t streaming_bytes(void) {
    size_t n;
    __asm__("rdsvl %0,#1" : "=r"(n));
    return n;
}

int linepot16_sme_available(void) {
    // Answered before the feature bits and the streaming vector length are read.
    if (!RRQ_ENABLE_SME) return 0;
    // The feature bits are process-wide. The vector length is checked on this thread.
    static atomic_int supported;
    int state=atomic_load_explicit(&supported,memory_order_relaxed);
    if (!state) {
        const char *names[]={"hw.optional.arm.FEAT_SME2","hw.optional.arm.FEAT_SME_F64F64"};
        state=1;
        for (size_t j=0;j<2;++j) {
            int value=0;
            size_t length=sizeof(value);
            if (sysctlbyname(names[j],&value,&length,NULL,0) || !value) state=-1;
        }
        atomic_store_explicit(&supported,state,memory_order_relaxed);
    }
    return state>0 && streaming_bytes()==64;
}

// K holds, per block and source node, 1/R, 1/R^3 and (with three powers) 1/R^5
// for eight targets. The outputs are contiguous: n values per target, then the
// next power. Four powers go as two pairs: K holds 1/R, 1/R^3 for every block,
// then 1/R^5, 1/R^7 for every block.
__attribute__((target("cpu=apple-m4"))) __arm_new("za") __arm_locally_streaming
static void accumulate(size_t n, size_t nq, size_t m, size_t powers, const double *k,
                       const double *p, double *out) {
    size_t passes = powers == 4 ? 2 : 1, each = powers == 4 ? 2 : powers;
    for (size_t pass=0; pass<passes; ++pass, out+=2*n*m)
        for (size_t begin=0; begin<m; begin+=8, k+=8*each*nq) {
            size_t count = m-begin < 8 ? m-begin : 8;
            double *o = out+begin*n;
            if (n == 16)
                linepot16_accumulate16(nq,count,k,p,o,o+n*m,o+2*n*m,each);
            else
                linepot16_accumulate24(nq,count,k,p,o,o+n*m,o+2*n*m,each);
        }
}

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
    const size_t stride = powers == 3 ? 24 : 16;
    for (size_t q=0; q<nq; ++q, sx+=3, k+=stride) {
        float64x2_t sx0=vdupq_n_f64(sx[0]), sx1=vdupq_n_f64(sx[1]), sx2=vdupq_n_f64(sx[2]);
        for (size_t v=0; v<4; ++v) {
            float64x2_t a=vsubq_f64(sx0,tx[v]), b=vsubq_f64(sx1,ty[v]), c=vsubq_f64(sx2,tz[v]);
            float64x2_t r2=vfmaq_f64(vfmaq_f64(vmulq_f64(a,a),b,b),c,c);
            float64x2_t inv=vdivq_f64(one,vsqrtq_f64(r2)), inv2=vmulq_f64(inv,inv);
            float64x2_t inv3=vmulq_f64(inv,inv2);
            vst1q_f64(k+2*v,inv);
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
void linepot16_line3_identity(int64_t n, int64_t m, int64_t stride, const double *sx,
    const double *wt,const double *tx,const int64_t *ids,
    double *w1,double *w3,double *w5,double *e1,double *e3,double *e5,int64_t max_power,
    double *w7,double *e7) {
    for (size_t j=0; j<(size_t)m; ++j) {
        size_t id=ids[j]-1, dst=id*stride;
        const double *x=tx+3*id;
        for (size_t k=0;k<(size_t)n;k+=2) {
            float64x2_t r2=radius2(x,sx+3*k), weight=vld1q_f64(wt+k);
            float64x2_t inv=vdivq_f64(vdupq_n_f64(1),vsqrtq_f64(r2));
            float64x2_t a=vmulq_f64(weight,inv),inv2=vmulq_f64(inv,inv);
            float64x2_t b=vmulq_f64(a,inv2);
            vst1q_f64(e1+dst+k,a);vst1q_f64(w1+dst+k,weight);
            if (max_power<3) continue;
            vst1q_f64(e3+dst+k,b);vst1q_f64(w3+dst+k,weight);
            if (max_power<5) continue;
            float64x2_t c=vmulq_f64(b,inv2);
            vst1q_f64(e5+dst+k,c);vst1q_f64(w5+dst+k,weight);
            if (max_power<7) continue;
            vst1q_f64(e7+dst+k,vmulq_f64(c,inv2));vst1q_f64(w7+dst+k,weight);
        }
    }
}

void linepot16_sme_weights(int64_t n,int64_t nq,int64_t m,int64_t stride,const double *sx,
    const double *p,const double *sx0,const double *tx,const int64_t *ids,
    double *w1,double *w3,double *w5,double *e1,double *e3,double *e5,double *work,
    int64_t max_power,double *w7,double *e7) {
    // work: packed targets (24 per block), outputs (3*n*m, 4*n*m with 1/R^7), 128 bytes
    // of alignment slack, then the inverse powers (8*nq per power and block).
    // max_power = 1 or 3 forms only 1/R and 1/R^3 and leaves the higher powers' w and
    // e alone; max_power = 7 adds 1/R^7 in w7 and e7.
    size_t blocks = ((size_t)m+7)/8, kinds = max_power==7 ? 4 : max_power==5 ? 3 : 2;
    size_t first = kinds==4 ? 2 : kinds;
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
        double *block = powers+8*first*j*(size_t)nq;
        if (kinds == 2) inverse_powers((size_t)nq,2,sx,packed+24*j,block,0);
        else if (kinds == 3) inverse_powers((size_t)nq,3,sx,packed+24*j,block,0);
        else inverse_powers((size_t)nq,4,sx,packed+24*j,block,higher+16*j*(size_t)nq);
    }
    if (linepot16_sme_available()) {
        // Entering and leaving streaming mode sets FPSR to 0x0800009f (every IEEE flag),
        // and the ZA FMLAs raise none themselves, so the caller's FPSR is put back as is.
        uint64_t fpsr=__arm_rsr64("fpsr");
        accumulate((size_t)n,(size_t)nq,(size_t)m,kinds,powers,p,out);
        __arm_wsr64("fpsr",fpsr);
    } else {
        // The same sums through dgemm, a block of eight targets at a time: w*P (n by nq)
        // times the block's inverse powers, which hold the nodes along their rows and
        // one column per power and target. Lanes past the last target repeat it.
        const double one=1, zero=0;
        const int rows=(int)n, nodes=(int)nq, columns=8*(int)first;
        double sums[24*24];
        const double *k=powers;
        double *o=out;
        for (size_t pass=0; pass<(kinds==4 ? 2u : 1u); ++pass, o+=2*(size_t)n*m)
            for (size_t begin=0; begin<(size_t)m; begin+=8, k+=(size_t)columns*nq) {
                size_t count = (size_t)m-begin < 8 ? (size_t)m-begin : 8;
                dgemm_("N","T",&rows,&columns,&nodes,&one,p,&rows,k,&columns,&zero,sums,&rows);
                for (size_t power=0; power<first; ++power)
                    memcpy(o+power*(size_t)n*m+begin*n, sums+8*power*n, count*n*sizeof(double));
            }
    }
    for (size_t j=0;j<(size_t)m;++j) {
        size_t id=ids[j]-1,dst=id*stride;
        const double *x=tx+3*id;
        const double *y=out+j*n;
        for (size_t k=0;k<(size_t)n;k+=2) {
            float64x2_t a=vld1q_f64(y+k);
            float64x2_t r2=radius2(x,sx0+3*k),r=vsqrtq_f64(r2),r3=vmulq_f64(r,r2);
            vst1q_f64(e1+dst+k,a);vst1q_f64(w1+dst+k,vmulq_f64(a,r));
            if (max_power<3) continue;
            float64x2_t b=vld1q_f64(y+k+n*m);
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
