#include <float.h>
#include <math.h>
#include <stdint.h>

enum { GL = 16 };

// Sum by residue modulo four, so the compiler can keep the loops in vectors.
static double sum_nodes(double s,const double *x) {
    for(int i=0;i<4;i++) s+=((x[i]+x[4+i])+x[8+i])+x[12+i];
    return s;
}

// Weights of a harmonic numerator R for the first (order 1) or second
// derivatives of its 1/|r| integral, with r=alpha*rot*(y-x) on one GL16 edge.
// Columns of w are 1/|r|, its gradient r/|r|^3 and its Hessian
// 3rr/|r|^5-I/|r|^3 (xx,xy,xz,yy,yz,zz). d is already local. Add the nodal
// parts of the solid angle's gradient and symmetric Hessian. On swapped
// edges w1 integrates all powers and the caller adds the root remainders.
int linepot16_line_nodal_r64(const double *restrict tx,const double *restrict y,const double *restrict d,
        const double *restrict rot,double alpha,int order,int swap,const double *restrict w1,
        const double *restrict w3,const double *restrict w5,int64_t ld,
        double *restrict w,double *restrict grad,double *restrict hess) {
    static const int row[6]={0,0,0,1,1,2},col[6]={0,1,2,1,2,2};
    double p[3][GL],x[3][GL],v[3][GL],c[3][GL],inv[GL],q[GL],c3[GL],c5[GL],s[GL];
    int bad=0;
    for(int k=0;k<GL;k++) for(int u=0;u<3;u++) {
        p[u][k]=y[3*k+u]-tx[u];
        v[u][k]=d[3*k+u];
    }
    for(int u=0;u<3;u++) for(int k=0;k<GL;k++)
        x[u][k]=alpha*((rot[u]*p[0][k]+rot[3+u]*p[1][k])+rot[6+u]*p[2][k]);
    for(int k=0;k<GL;k++) {
        const double r2=(x[0][k]*x[0][k]+x[1][k]*x[1][k])+x[2][k]*x[2][k];
        // Reject coincident, overflowing and NaN distances.
        bad|=!(r2>0)|!(r2<=DBL_MAX);
        inv[k]=1.0/r2;
        q[k]=sqrt(inv[k]);
        c[0][k]=x[1][k]*v[2][k]-x[2][k]*v[1][k];
        c[1][k]=x[2][k]*v[0][k]-x[0][k]*v[2][k];
        c[2][k]=x[0][k]*v[1][k]-x[1][k]*v[0][k];
        w[k]=w1[k]*q[k];
    }
    if(swap) for(int k=0;k<GL;k++) c3[k]=w[k]*inv[k];
    else     for(int k=0;k<GL;k++) c3[k]=w3[k]*(q[k]*inv[k]);
    for(int u=0;u<3;u++) {
        for(int k=0;k<GL;k++) {
            w[(1+u)*ld+k]=c3[k]*x[u][k];
            s[k]=c3[k]*c[u][k];
        }
        grad[u]=sum_nodes(grad[u],s);
    }
    if(order<2) return bad;
    if(swap) for(int k=0;k<GL;k++) c5[k]=3.0*(c3[k]*inv[k]);
    else     for(int k=0;k<GL;k++) c5[k]=3.0*(w5[k]*(q[k]*(inv[k]*inv[k])));
    for(int l=0;l<6;l++) {
        const int i=row[l],j=col[l];
        const double delta=i==j;
        for(int k=0;k<GL;k++) {
            w[(4+l)*ld+k]=c5[k]*x[i][k]*x[j][k]-delta*c3[k];
            // The e_i x d terms are antisymmetric and drop out.
            s[k]=0.5*c5[k]*(x[i][k]*c[j][k]+x[j][k]*c[i][k]);
        }
        hess[l]=sum_nodes(hess[l],s);
    }
    return bad;
}
