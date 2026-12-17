/* Each SIMD lane belongs to a target, never to a polynomial term. */
#include <complex.h>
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

static inline zvec mul(zvec a,zvec b)
{
    return (zvec){a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x};
}

static inline zvec add(zvec a,zvec b)
{
    return (zvec){a.x+b.x,a.y+b.y};
}

/* Preserve the target-centered scalar Legendre recurrence and the order of
 * its three component sums. A Muller step only needs the function value. */
static inline void series(int n,const double *coef,const vec origin[3],zvec t,
                          int newton,zvec *f,zvec *df)
{
    zvec prev={fill(1),fill(0)}, cur=t, dprev={0}, dcur=prev, u[3],v[3];
    for(int c=0;c<3;c++){
        double h=coef[c*n+1];
        u[c]=(zvec){origin[c]+h*t.x,h*t.y};
        v[c]=(zvec){fill(h),fill(0)};
    }
    for(int l=1;l<n-1;l++){
        double a=2*l+1,b=l,h=l+1;
        zvec p=mul((zvec){a*t.x,a*t.y},cur);
        p=(zvec){(p.x-b*prev.x)/h,(p.y-b*prev.y)/h};
        if(newton){
            zvec q=add(cur,mul(t,dcur));
            zvec next={(a*q.x-b*dprev.x)/h,(a*q.y-b*dprev.y)/h};
            dprev=dcur; dcur=next;
        }
        for(int c=0;c<3;c++){
            double w=coef[c*n+l+1];
            u[c]=add(u[c],(zvec){w*p.x,w*p.y});
            if(newton)v[c]=add(v[c],(zvec){w*dcur.x,w*dcur.y});
        }
        prev=cur;
        cur=p;
    }
    *f=add(add(mul(u[0],u[0]),mul(u[1],u[1])),mul(u[2],u[2]));
    if(newton){
        zvec s=add(add(mul(u[0],v[0]),mul(u[1],v[1])),mul(u[2],v[2]));
        *df=(zvec){2.0*s.x,2.0*s.y};
    }
}

/* Keep each root's own Newton history for Muller. Complex division,
 * square root and convergence use the scalar library's scaled arithmetic.
 * Only converged lanes are committed. The caller retries failures. */
void rootfinder16_refine_avx2(int64_t n,const double *coef,int64_t count,
       const int64_t *pairs,const double *tx,int64_t edges,int64_t edge,
       const double complex *seed,double complex *root,int64_t *ok)
{
    for(int64_t start=0;start<count;start+=4){
        int size=count-start<4?(int)(count-start):4,live=(1<<size)-1;
        vec origin[3];
        zvec t;
        double complex last[4]={0},older[4]={0},flast[4]={0},folder[4]={0};
        double target[3][4];
        for(int j=0;j<4;j++){
            int64_t k=pairs[start+(j<size?j:0)], pos=k*edges+edge;
            ok[pos]=0;
            t.x[j]=creal(seed[pos]); t.y[j]=cimag(seed[pos]);
            for(int c=0;c<3;c++)target[c][j]=tx[3*k+c];
        }
        for(int c=0;c<3;c++)origin[c]=coef[c*n]-_mm256_loadu_pd(target[c]);
        for(int iter=0;live && iter<40;iter++){
            zvec value,slope={0};
            if(iter<20)series(n,coef,origin,t,1,&value,&slope);
            else series(n,coef,origin,t,0,&value,&slope);
            for(int j=0;j<size;j++)if(live&(1<<j)){
                double complex x=CMPLX(t.x[j],t.y[j]),f=CMPLX(value.x[j],value.y[j]),step;
                if(iter<20){
                    step=-f/CMPLX(slope.x[j],slope.y[j]);
                }else{
                    double complex q=(x-last[j])/(last[j]-older[j]),r=q+1;
                    double complex a=q*f-q*r*flast[j]+q*q*folder[j];
                    double complex b=(2*q+1)*f-r*r*flast[j]+q*q*folder[j];
                    double complex c=r*f,disc=csqrt(b*b-4*a*c);
                    double complex plus=b+disc,minus=b-disc;
                    step=-(x-last[j])*2*c/(cabs(plus)>cabs(minus)?plus:minus);
                }
                older[j]=last[j]; last[j]=x;
                folder[j]=flast[j]; flast[j]=f;
                x+=step;
                if(!isfinite(creal(x)) || !isfinite(cimag(x))){
                    live&=~(1<<j);
                }else if(cabs(step)<1e-15){
                    int64_t pos=pairs[start+j]*edges+edge;
                    root[pos]=x; ok[pos]=1; live&=~(1<<j);
                }else{
                    t.x[j]=creal(x); t.y[j]=cimag(x);
                }
            }
        }
    }
}
#pragma GCC pop_options
