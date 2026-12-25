/* The guesses and marks of line_quad_l4_screen_r64, four targets at a time. */
#include "roots.h"

#pragma GCC push_options
#pragma GCC target("avx2")
static void seeds(int64_t m,const double *tx,int64_t n,int64_t edges,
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
#pragma GCC pop_options

int rootfinder16_initial_guesses_r64(int64_t m,const double *tx,int64_t n,int64_t edges,
        const double *gl,const double *sx,const double *bounds,double major,double minor,
        double complex *seed,int8_t *marked,int keep)
{
    if ((n != 16 && n != 24) || !use_avx2()) return 1;
    seeds(m,tx,n,edges,gl,sx,bounds,major,minor,seed,marked,keep);
    return 0;
}
