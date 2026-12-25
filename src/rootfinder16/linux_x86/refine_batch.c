#include "roots.h"

enum { max_coeff = 24 };

#pragma GCC push_options
#pragma GCC target("avx2,fma")
/* Refine four roots on one edge. The caller retries failed lanes with
 * the scalar Newton/Muller solver, using their original seeds. */
static void refine(int64_t n,const double *coef,int64_t count,
       const int64_t *pairs,const double *tx,int64_t edges,int64_t edge,
       const double complex *seed,double complex *root,int64_t *ok)
{
    enum { max_iter = 20 };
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

int rootfinder16_refine_edge_r64(int64_t n,const double *coef,int64_t count,
       const int64_t *pairs,const double *tx,int64_t edges,int64_t edge,
       const double complex *seed,double complex *root,int64_t *ok)
{
    if (n < 2 || n > max_coeff || !use_avx2()) return 1;
    refine(n,coef,count,pairs,tx,edges,edge,seed,root,ok);
    return 0;
}
