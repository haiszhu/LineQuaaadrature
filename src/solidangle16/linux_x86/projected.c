/* Project four SSQ targets on one edge in parallel. Each column of the
 * Legendre transform acts on the target-relative geometry, preserving
 * small displacements even on globally translated meshes. */
#include <complex.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC push_options
#pragma GCC target("avx2")
typedef __m256d vec;
typedef struct { vec x,y; } zvec;

static inline zvec mul(zvec a,zvec b)
{
    return (zvec){a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};
}
static inline zvec add(zvec a,zvec b)
{
    return (zvec){a.x+b.x,a.y+b.y};
}
static inline zvec scale(double c,zvec a)
{
    return (zvec){c*a.x,c*a.y};
}
static inline vec dot(vec d[3],const double *u)
{
    return d[0]*u[0]+d[1]*u[1]+d[2]*u[2];
}

static int project(int64_t m,int n,const double *tx,const double *sx,int64_t stride,
       const int64_t *route,const double complex *seed,const double *e1,const double *e2,
       const double *leg,const double *first,const double *second,double complex *roots)
{
    for(int64_t j=0;j<m;){
        int count=0;
        int64_t ids[4];
        while(j<m && count<4){
            if(route[j*stride]==4)ids[count++]=j;
            j++;
        }
        if(!count)break;
        double target[3][4];
        zvec z={0};
        for(int l=0;l<4;l++){
            int64_t id=ids[l<count?l:0];
            for(int c=0;c<3;c++)target[c][l]=tx[3*id+c];
            z.x[l]=creal(seed[id*stride]);
            z.y[l]=cimag(seed[id*stride]);
        }
        vec d[24][3];
        zvec a[24]={0},b[24];
        for(int k=0;k<n;k++)for(int c=0;c<3;c++)d[k][c]=sx[3*k+c]-_mm256_loadu_pd(target[c]);
        for(int i=0;i<n;i++){
            vec ch[3]={0};
            for(int k=0;k<n;k++)for(int c=0;c<3;c++)ch[c]+=leg[k*n+i]*d[k][c];
            a[i]=(zvec){dot(ch,e1),dot(ch,e2)};
        }
        b[n-1]=(zvec){0};
        b[n-2]=a[n-1];
        for(int k=n-3;k>=0;k--) b[k]=add(a[k+1],b[k+2]);
        for(int k=0;k<n;k++) b[k]=scale(2*k+1,b[k]);

        int live=(1<<count)-1;
        for(int iter=0;iter<20 && live;iter++){
            zvec prev={_mm256_set1_pd(1),_mm256_setzero_pd()},cur=z;
            zvec f=add(a[0],mul(a[1],z)),df=add(b[0],mul(b[1],z));
            for(int k=2;k<n;k++){
                zvec p=add(mul(scale(first[k-1],z),cur),scale(-second[k-1],prev));
                f=add(f,mul(a[k],p));
                df=add(df,mul(b[k],p));
                prev=cur;
                cur=p;
            }
            for(int l=0;l<count;l++)if(live&(1<<l)){
                double complex step=CMPLX(f.x[l],f.y[l])/CMPLX(df.x[l],df.y[l]);
                z.x[l]-=creal(step);
                z.y[l]-=cimag(step);
                if(creal(step)*creal(step)+cimag(step)*cimag(step)<=fmax(1e-16*z.y[l]*z.y[l],1e-30)){
                    roots[ids[l]]=CMPLX(z.x[l],z.y[l]);
                    live&=~(1<<l);
                }
            }
        }
        if(live)return 0; /* Retry this edge through the reference solver. */
    }
    return 1;
}

static double sum4(vec a)
{
    __m128d b=_mm_add_pd(_mm256_castpd256_pd128(a),_mm256_extractf128_pd(a,1));
    return _mm_cvtsd_f64(_mm_add_sd(b,_mm_unpackhi_pd(b,b)));
}

static void sums4(int64_t n,const double *tx,const double *sx,const double *e1,const double *e2,
       const double *qhat,const double *dgamma,const double *t,const double *w,const double *w1,
       const double *w12,const double *z,const double *root,double *sums)
{
    vec s0=_mm256_setzero_pd(),s1=s0,s2=s0;
    for(int64_t k=0;k<n;k+=4){
        const double *s=sx+3*k,*g=dgamma+2*k;
        vec d[3];
        for(int c=0;c<3;c++)d[c]=_mm256_setr_pd(s[c],s[3+c],s[6+c],s[9+c])-tx[c];
        vec re=dot(d,e1),im=dot(d,e2),a=dot(d,qhat)/_mm256_sqrt_pd(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
        vec gr=_mm256_setr_pd(g[0],g[2],g[4],g[6]),gi=_mm256_setr_pd(g[1],g[3],g[5],g[7]);
        vec x=_mm256_loadu_pd(t+k),u=x-root[0],v=x-z[0];
        vec h=(gi*re-gr*im)/(re*re+im*im)-root[1]/(u*u+root[1]*root[1]);
        s0+=_mm256_loadu_pd(w+k)*h;
        s1+=_mm256_loadu_pd(w1+k)*(a*h);
        s2+=_mm256_loadu_pd(w12+k)*(_mm256_sqrt_pd(v*v+z[1]*z[1])*a);
    }
    sums[0]=sum4(s0);
    sums[1]=sum4(s1);
    sums[2]=sum4(s2);
}
#pragma GCC pop_options

int solidangle16_root_sums_r64(int64_t n,const double *tx,const double *sx,const double *e1,const double *e2,
       const double *qhat,const double *dgamma,const double *t,const double *w,const double *w1,
       const double *w12,const double *z,const double *root,double *sums)
{
    if(n%4 || !__builtin_cpu_supports("avx2"))return 1;
    sums4(n,tx,sx,e1,e2,qhat,dgamma,t,w,w1,w12,z,root,sums);
    return 0;
}

int solidangle16_project_r64(int64_t m,int64_t n,const double *tx,const double *sx,int64_t stride,
       const int64_t *route,const double complex *seed,const double *e1,const double *e2,
       const double *leg,const double *first,const double *second,double complex *roots)
{
    const char *b=getenv("LP16_LAPLACE_BACKEND");
    if((n!=16 && n!=24) || !b || strcmp(b,"avx2") || !__builtin_cpu_supports("avx2"))return 1;
    return !project(m,(int)n,tx,sx,stride,route,seed,e1,e2,leg,first,second,roots);
}
