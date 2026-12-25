/* Many roots of one order-16 edge: declined, and the plain code of rootfinder.f90 runs. */
#include <stdint.h>

int rootfinder16_refine_edge_r64(int64_t nc, const double *coef, int64_t count,
                                 const int64_t *pairs, const double *tx,
                                 int64_t edges, int64_t edge,
                                 const double _Complex *tinit,
                                 double _Complex *troot, int64_t *flags)
{
    (void)nc; (void)coef; (void)count; (void)pairs; (void)tx; (void)edges; (void)edge; (void)tinit;
    (void)troot; (void)flags;
    return 1;
}
