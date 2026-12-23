/* Each SIMD lane belongs to a target, never to a polynomial term. */
#include <complex.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int rootfinder16_use_avx2(void)
{
    const char *b = getenv("LP16_LAPLACE_BACKEND");
    return b && !strcmp(b,"avx2") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

#pragma GCC push_options
#pragma GCC target("avx2")
typedef __m256d vec;
typedef struct { vec x, y; } zvec;
static inline vec fill(double x) { return _mm256_set1_pd(x); }
static inline vec dot(vec a[3], vec b[3]) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
static inline vec pick(vec a, vec b, vec mask) { return _mm256_blendv_pd(a,b,mask); }
static inline vec less(vec a, vec b) { return _mm256_cmp_pd(a,b,_CMP_LT_OQ); }

void rootfinder16_seeds_avx2(int64_t m,const double *tx,int64_t n,int64_t edges,
        const double *gl,const double *sx,const double *bounds,double major,double minor,
        double complex *seed,int8_t *marked,int keep)
{
    for (int64_t e=0;e<edges;e++) {
        const double *s=sx+3*n*e, *b=bounds+8*e;
        for (int64_t i=0;i<m;i+=4) {
            int size=(m-i<4)?(int)(m-i):4;
            vec t[3],v[3],d[3];
            for(int c=0;c<3;c++){
                const double *r=tx+3*i+c;
                t[c]=_mm256_setr_pd(r[0],r[size>1?3:0],r[size>2?6:0],r[size>3?9:0]);
            }
            int skip=0;
            if (!keep) {
                for(int c=0;c<3;c++)v[c]=t[c]-b[c];
                vec u=(v[0]*b[3]+v[1]*b[4]+v[2]*b[5])*b[6];
                u=_mm256_max_pd(fill(0),_mm256_min_pd(fill(1),u));
                for(int c=0;c<3;c++)d[c]=v[c]-u*b[3+c];
                skip=_mm256_movemask_pd(less(fill(b[7]),dot(d,d)));
                for(int j=0;j<size;j++)if(skip&(1<<j)){
                    seed[(i+j)*edges+e]=CMPLX(NAN,NAN);
                    marked[(i+j)*edges+e]=0;
                }
                if(skip==15)continue;
            }
            vec first=fill(1e16),second=first,a=fill(0),bidx=a;
            for(int k=0;k<n;k++){
                for(int c=0;c<3;c++)d[c]=s[c*n+k]-t[c];
                vec r=dot(d,d), low=less(r,first), next=less(r,second);
                /* Strict comparisons retain the earliest node at ties. */
                bidx=pick(pick(bidx,fill(k),next),a,low);
                second=pick(pick(second,r,next),first,low);
                first=pick(first,r,low);
                a=pick(a,fill(k),low);
            }
            __m128i ia=_mm256_cvttpd_epi32(a), ib=_mm256_cvttpd_epi32(bidx);
            vec ga=_mm256_i32gather_pd(gl,ia,8),gb=_mm256_i32gather_pd(gl,ib,8);
            for(int c=0;c<3;c++){
                vec u=_mm256_i32gather_pd(s+c*n,ia,8);
                v[c]=u-_mm256_i32gather_pd(s+c*n,ib,8);
                d[c]=t[c]-u;
            }
            vec h=1.0/dot(v,v), proj=dot(d,v);
            vec x=ga+(ga-gb)*proj*h;
            vec y=_mm256_sqrt_pd(_mm256_max_pd(fill(0),dot(d,d)-proj*proj*h))*(ga-gb)*_mm256_sqrt_pd(h);
            vec pos=_mm256_max_pd(fill(-1),_mm256_min_pd(fill(1),x));
            vec panel=_mm256_min_pd(fill(16),1.0+_mm256_floor_pd(8.0*(pos+1.0)));
            vec re=(16.0*(x+1.0)-(2.0*panel-1.0))*major,im=16.0*y*minor;
            int mask=_mm256_movemask_pd(less(re*re+im*im,fill(1)));
            for(int j=0;j<size;j++)if(!(skip&(1<<j))){
                seed[(i+j)*edges+e]=CMPLX(x[j],y[j]);
                marked[(i+j)*edges+e]=(mask>>j)&1;
            }
        }
    }
}

#pragma GCC target("avx2,fma")

/* Refine four roots on one edge. The caller retries failed lanes with
 * the scalar Newton/Muller solver, using their original seeds. */
void rootfinder16_refine_avx2(int64_t n,const double *coef,int64_t count,
       const int64_t *pairs,const double *tx,int64_t edges,int64_t edge,
       const double complex *seed,double complex *root,int64_t *ok)
{
    /* line_quad_l4_refine_r64 dispatches here for 2 to 24 coefficients. */
    enum { max_coeff = 24, max_iter = 20 };
    double monic[max_coeff][6], beta[max_coeff];
    double gamma=1, prev=1;
    /* Fold the leading Legendre coefficients into the three coordinates
     * and their derivatives. One monic recurrence serves all six sums. */
    for(int k=0;k<n;k++){
        for(int c=0;c<3;c++){
            double sum=0;
            for(int j=k+1;j<n;j+=2) sum+=coef[c*n+j];
            monic[k][c]=gamma*coef[c*n+k];
            monic[k][c+3]=gamma*((2*k+1)*sum);
        }
        double alpha=(2.0*k+1)/(k+1);
        beta[k]=(-(double)k/(k+1))/(alpha*prev);
        gamma*=alpha;
        prev=alpha;
    }

    int64_t next=0, slot[4];
    int live=0;
    vec origin[3]={0}, remaining={0};
    zvec t={0};
    while(live || next<count){
        /* Refill only finished lanes. Each slot keeps its own iteration budget. */
        int vacant=15 & ~live;
        while(vacant && next<count){
            int lane=__builtin_ctz(vacant);
            vacant&=vacant-1;
            live|=1<<lane;
            int64_t j=pairs[next++], pos=j*edges+edge;
            if(next+8<count) __builtin_prefetch(tx+3*pairs[next+8]);
            slot[lane]=pos;
            t.x[lane]=creal(seed[pos]);
            t.y[lane]=cimag(seed[pos]);
            /* Center before summation for short edges in global coordinates. */
            for(int c=0;c<3;c++) origin[c][lane]=monic[0][c]-tx[3*j+c];
            remaining[lane]=max_iter;
        }

        /* Retain the monic terms in L1 so the six complex sums can use
         * the YMM registers without also holding the recurrence state. */
        zvec terms[max_coeff];
        zvec p={fill(1),fill(0)}, q=t;
        for(int k=2;k<n;k++){
            vec b=fill(beta[k-1]);
            zvec h;
            h.x=_mm256_fmadd_pd(t.x,q.x,_mm256_fnmadd_pd(t.y,q.y,b*p.x));
            h.y=_mm256_fmadd_pd(t.x,q.y,_mm256_fmadd_pd(t.y,q.x,b*p.y));
            terms[k]=h;
            p=q;
            q=h;
        }
        zvec v[6];
        for(int c=0;c<6;c++){
            vec a=fill(monic[1][c]);
            v[c].x=_mm256_fmadd_pd(t.x,a,c<3?origin[c]:fill(monic[0][c]));
            v[c].y=t.y*a;
        }
        for(int k=2;k<n;k++){
            zvec h=terms[k];
            for(int c=0;c<6;c++){
                vec a=fill(monic[k][c]);
                v[c].x=_mm256_fmadd_pd(a,h.x,v[c].x);
                v[c].y=_mm256_fmadd_pd(a,h.y,v[c].y);
            }
        }

        /* F = d.d, G = d.d', H = d'.d'. The step is -F/(2G). */
        zvec f={0}, g={0}, h={0};
        for(int c=0;c<3;c++){
            zvec a=v[c], b=v[c+3];
            f.x=_mm256_fnmadd_pd(a.y,a.y,_mm256_fmadd_pd(a.x,a.x,f.x));
            f.y=_mm256_fmadd_pd(a.x,a.y,f.y);
            g.x=_mm256_fnmadd_pd(a.y,b.y,_mm256_fmadd_pd(a.x,b.x,g.x));
            g.y=_mm256_fmadd_pd(a.y,b.x,_mm256_fmadd_pd(a.x,b.y,g.y));
            h.x=_mm256_fnmadd_pd(b.y,b.y,_mm256_fmadd_pd(b.x,b.x,h.x));
            h.y=_mm256_fmadd_pd(b.x,b.y,h.y);
        }
        f.y+=f.y;
        h.y+=h.y;
        vec den=_mm256_fmadd_pd(g.y,g.y,g.x*g.x);
        vec valid=_mm256_and_pd(less(fill(DBL_MIN),den),less(den,fill(DBL_MAX/4)));
        vec scale=fill(-0.5)/pick(fill(1),den,valid);
        vec dx=scale*_mm256_fmadd_pd(f.y,g.y,f.x*g.x);
        vec dy=scale*_mm256_fnmadd_pd(f.x,g.y,f.y*g.x);
        t.x+=dx;
        t.y+=dy;

        /* As on NEON, stop for a small step or if 2 |H| |dt|^2 < tol |G|.
         * The squared test needs neither a complex division nor a norm. */
        const double tol=1e-15;
        vec dt2=_mm256_fmadd_pd(dy,dy,dx*dx);
        vec hh=_mm256_fmadd_pd(h.y,h.y,h.x*h.x);
        vec stop=_mm256_or_pd(less(dt2,fill(tol*tol)),less((4*hh)*(dt2*dt2),den*(tol*tol)));
        remaining-=fill(1);
        int success=_mm256_movemask_pd(_mm256_and_pd(valid,stop));
        int pending=_mm256_movemask_pd(_mm256_and_pd(valid,less(fill(0),remaining)));
        int finished=live & (success | ~pending);
        live&=~finished;
        for(int bits=finished;bits;bits&=bits-1){
            int lane=__builtin_ctz(bits);
            ok[slot[lane]]=(success>>lane)&1;
            if(success&(1<<lane)) root[slot[lane]]=CMPLX(t.x[lane],t.y[lane]);
        }
    }
}
#pragma GCC pop_options
