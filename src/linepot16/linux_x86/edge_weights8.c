/* The vector C that serves every platform, with AVX2 instructions and fused multiply-adds. */
#pragma GCC target("avx2,fma")
#include "../portable/edge_weights8.c"
