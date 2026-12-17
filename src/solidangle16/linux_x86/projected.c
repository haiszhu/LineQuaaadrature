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
                if(cabs(step)<=fmax(1e-8*fabs(z.y[l]),1e-15)){
                    roots[ids[l]]=CMPLX(z.x[l],z.y[l]);
                    live&=~(1<<l);
                }
            }
        }
        if(live)return 0; /* Retry this edge through the reference solver. */
    }
    return 1;
}
#pragma GCC pop_options

int solidangle16_project_avx2(int64_t m,int64_t n,const double *tx,const double *sx,int64_t stride,
       const int64_t *route,const double complex *seed,const double *e1,const double *e2,
       const double *leg,const double *first,const double *second,double complex *roots)
{
    const char *b=getenv("LP16_LAPLACE_BACKEND");
    if((n!=16 && n!=24) || !b || strcmp(b,"avx2") || !__builtin_cpu_supports("avx2"))return 0;
    return project(m,(int)n,tx,sx,stride,route,seed,e1,e2,leg,first,second,roots);
}
