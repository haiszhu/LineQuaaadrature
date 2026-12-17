// Singularity-swap line weights of triangular patches in FP32, one source
// patch per threadgroup and one thread per level-4 target-edge pair, after
// src/linux_cuda/ssq_fp32.cu (ssq16_cuda_weights_r32, src/linux_cuda/fp32.md).
// With z = a + ib the root of the pair's squared distance and r(t) = |t - z|,
//   S_j = sum_k leg(k+1,j) H_k,   H_k = int P_k/r over [-1,1],
//   w1(j) = r(t_j) S_j,
//   w3(j) = r(t_j) [S_j - (K_n + (t_j - a) J_n)/P_n'(t_j)],
// with J_n = int P_n/r^3, K_n = int (t-a) P_n/r^3 and
// 1/P_n'(t_j) = n leg(n,j)/(2n-1). Inputs and outputs are FP32. The seeds and
// the recurrences keep their rounding residual in a second float, as
// src/linux_cuda/float_pair.cuh does; the projection is plain FP32 with FMAs.
// With fifth, after ssq16_cuda_weights5_r32, also
//   w5(j) = w3(j) - r(t_j)^3 (G_n + (t_j - a) F_n)/P_n'(t_j),
// F_n = int P_n/r^5 and G_n = int (t-a) P_n/r^5.
// Levels 0-3 belong to the uniform refinement and are left alone.
//
// The host supplies THREADS (threads in a threadgroup) and BATCH (targets per
// pass over the queue).
#include <metal_stdlib>
using namespace metal;

// Metal's safe math mode still fuses a*b+c into one rounding, which would
// change the compensated sums. Round every operation as written and recover
// product errors with explicit fma(), as the CUDA kernel does with
// --fmad=false.
#pragma METAL fp contract(off)

struct Pair {
    float h, l;
};

static inline Pair norm(float a, float b)
{
    const float s = a + b;
    return Pair{s, b - (s - a)};
}

static inline Pair sum(float a, float b)
{
    const float s = a + b, d = s - a;
    return Pair{s, (a - (s - d)) + (b - d)};
}

static inline Pair operator+(Pair x, Pair y)
{
    const Pair s = sum(x.h, y.h);
    return norm(s.h, s.l + (x.l + y.l));
}

static inline Pair operator-(Pair x, Pair y)
{
    return x + Pair{-y.h, -y.l};
}

static inline Pair prod(float x, float y)
{
    const float p = x * y;
    return Pair{p, fma(x, y, -p)};
}

static inline Pair operator*(Pair x, Pair y)
{
    const Pair p = prod(x.h, y.h);
    return norm(p.h, p.l + fma(x.h, y.l, x.l * y.h));
}

static inline Pair operator*(float x, Pair y)
{
    const Pair p = prod(x, y.h);
    return norm(p.h, fma(x, y.l, p.l));
}

static inline Pair operator/(Pair x, Pair y)
{
    const float q = x.h / y.h, r = fma(-q, y.h, x.h) + fma(-q, y.l, x.l);
    return norm(q, r / y.h);
}

static inline Pair reciprocal(int k)
{
    const float r = 1.0f / float(k);
    return Pair{r, r * fma(-r, float(k), 1.0f)};
}

static inline Pair root(Pair x)
{
    const float r = sqrt(x.h);
    return norm(r, (fma(-r, r, x.h) + x.l) / (2 * r));
}

// Scale to [1/sqrt(2), sqrt(2)), then 2 atanh((m-1)/(m+1)).
static inline Pair logarithm(Pair x)
{
    const Pair ln2 = Pair{0x1.62e43p-1f, -0x1.05c61p-29f}, one = Pair{1, 0};
    const uint bits = as_type<uint>(x.h);
    const int e = int(bits >> 23) - 127 + int((bits & 0x7fffffu) >= 0x3504f3u);
    const float scale = as_type<float>(uint(127 - e) << 23);
    const Pair m = Pair{x.h * scale, x.l * scale};
    const Pair t = (m - one) / (m + one), u = t * t;
    float tail = 1.0f / 19;
    for (int k = 17; k >= 9; k -= 2) tail = fma(tail, u.h, 1.0f / float(k));
    Pair p = Pair{tail, 0};
    for (int k = 7; k >= 1; k -= 2) p = reciprocal(k) + u * p;
    return float(e) * ln2 + 2.0f * (t * p);
}

// int_s^inf dt/(t^2 + b^2)^(5/2) with u = sqrt(s^2 + b^2)
static inline Pair tail5(Pair u, Pair s)
{
    return (2.0f * u + s) / (3.0f * (u * u * u) * ((u + s) * (u + s)));
}

// H_k for k < N, J_N and K_N. With D_p = int P_p'/r: integrating (r P_p)'
// gives the H recurrence and advances D, Bonnet's recurrence advances J
// through int t P_p/r^3 = a J_p + K_p, and K_p = D_p - [P_p/r] by parts.
// With fifth also F_N and G_N: Bonnet's recurrence advances F through
// int t P_p/r^5 = a F_p + G_p, and G_p = (int P_p'/r^3 - [P_p/r^3])/3 by
// parts, the integral advancing with J as D does with H.
// Returns 0, 1 for a nonfinite root, 2 for a real root in [-1,1], 3 for an
// overflow or a logarithm argument out of range.
template <int N, bool fifth>
static inline int moments(float a, float b, thread float *H, thread float &JN, thread float &KN, thread float &FN,
                          thread float &GN)
{
    if (!isfinite(a) || !isfinite(b)) return 1;
    b = fabs(b);
    if (b == 0 && fabs(a) <= 1) return 2;
    const Pair zero = Pair{0, 0};
    const Pair d = prod(b, b), c = prod(a, a) + d;
    const Pair l = sum(1, a), r = sum(1, -a);
    const Pair u = root(l * l + d), v = root(r * r + d);
    const Pair outer = sum(1, fabs(a)) + (a >= 0 ? u : v);
    const Pair gap = sum(1, -fabs(a)), near_end = a >= 0 ? v : u;
    const Pair ratio = gap.h > 0 ? (outer * (near_end + gap)) / d : outer / (near_end - gap);
    if (!(ratio.h >= 1 && ratio.h < 0x1p126f)) return 3;
    const Pair both = u + v, diff = Pair{-4 * a, 0} / both, uv = u * v;
    Pair h = logarithm(ratio);
    // At |a| = 1 the product b^2 u v can underflow even for a finite J_0.
    Pair j = fabs(a) > 1 ? Pair{4 * a, 0} / (uv * (l * v - r * u)) : ((l * v + r * u) / uv) / d;
    Pair k = diff / uv, hp = zero, jp = zero, d0 = zero, d1 = zero;
    const Pair even = k, odd = Pair{-both.h, -both.l} / uv;
    Pair f = zero, g = zero, fp = zero, gd0 = zero, gd1 = zero, ge = zero, go = zero;
    if (fifth) {
        const Pair iu = Pair{1, 0} / (u * u * u), iv = Pair{1, 0} / (v * v * v);
        if (fabs(a) > 1)
            f = tail5(near_end, sum(fabs(a), -1)) - tail5(a >= 0 ? u : v, sum(fabs(a), 1));
        else
            f = (l * iu + r * iv + 2.0f * j) / (3.0f * d);
        ge = iu - iv;
        go = -1.0f * (iu + iv);
        g = ge * reciprocal(3);
    }
    bool ok = true;
    for (int p = 0; p < N; ++p) {
        H[p] = h.h;
        ok = ok && isfinite(h.h) && isfinite(j.h);
        if (fifth) {
            ok = ok && isfinite(f.h);
            Pair fn = a * f + g;
            fn = (float(2 * p + 1) * fn - float(p) * fp) * reciprocal(p + 1);
            const Pair gn = float(2 * p + 1) * j + gd0;
            gd0 = gd1;
            gd1 = gn;
            g = (gn + (p % 2 ? ge : go)) * reciprocal(3);
            fp = f;
            f = fn;
        }
        const Pair end = p % 2 ? both : diff;
        Pair jn = a * j + k;
        const Pair rhs = end + float(2 * p + 1) * (a * h) + (2 * a) * d0 - (Pair{1, 0} + c) * d1;
        const Pair hn = (float(2 * p + 1) * rhs + float(p * p) * hp) * reciprocal((p + 1) * (p + 1));
        const Pair dn = float(2 * p + 1) * h + d0;
        d0 = d1;
        d1 = dn;
        jn = (float(2 * p + 1) * jn - float(p) * jp) * reciprocal(p + 1);
        k = dn + (p % 2 ? even : odd);
        hp = h;
        h = hn;
        jp = j;
        j = jn;
    }
    JN = j.h;
    KN = k.h;
    FN = f.h;
    GN = g.h;
    ok = ok && isfinite(j.h) && isfinite(k.h) && isfinite(f.h) && isfinite(g.h);
    return ok ? 0 : 3;
}

// offsets(patches+1) and levels(3,pairs) int; roots(2,3,pairs), real then
// imaginary; gl(N); leg(N,N), leg(k+1,j) = (k+1/2) w_j P_k(gl(j)), of which
// the first half of the columns is read and parity gives the rest; w1 and w3
// (N,3,pairs), and w5 with fifth; info(3,pairs) int.
template <int N, bool fifth>
static void weights(const device int *offsets, const device int *levels, const device float2 *roots,
                    const device float *gl, const device float *leg, device float *w1, device float *w3,
                    device float *w5, device int *info, uint patch, int self, threadgroup ushort *tasks,
                    threadgroup atomic_int *used)
{
    const int start = offsets[patch], count = offsets[patch + 1] - start;
    if (count <= 0) return;
    for (int base = 0; base < count; base += BATCH) {
        if (self == 0) atomic_store_explicit(used, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int size = min(BATCH, count - base);
        const uint first = 3 * uint(start + base);
        for (int u = self; u < 3 * size; u += THREADS) {
            if (levels[first + uint(u)] == 4)
                tasks[atomic_fetch_add_explicit(used, 1, memory_order_relaxed)] = ushort(u);
            else
                info[first + uint(u)] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int queued = atomic_load_explicit(used, memory_order_relaxed);
        for (int id = self; id < queued; id += THREADS) {
            const uint slot = first + uint(tasks[id]), out = slot * uint(N);
            const float2 z = roots[slot];
            float H[N], jn, kn, fn, gn, one[N], three[N], five[N];
            int status = moments<N, fifth>(z.x, z.y, H, jn, kn, fn, gn);
            if (status == 0) {
                bool finite = true;
                for (int node = 0; node < N / 2; ++node) {
                    // The even and the odd degrees, each in its own FMA chain.
                    float eh = 0, oh = 0;
                    for (int p = 0; p < N; p += 2) {
                        eh = fma(leg[node * N + p], H[p], eh);
                        oh = fma(leg[node * N + p + 1], H[p + 1], oh);
                    }
                    const float dx = gl[node] - z.x, dy = gl[N - 1 - node] - z.x;
                    const float left = sqrt(fma(dx, dx, z.y * z.y)), right = sqrt(fma(dy, dy, z.y * z.y));
                    // For even N the inverse derivative flips sign at the mirror.
                    const float inv = leg[node * N + N - 1] * (float(N) / float(2 * N - 1));
                    const float a = (eh + oh) * left, c = (eh - oh) * right;
                    const float b = fma(-inv, fma(dx, jn, kn), eh + oh) * left;
                    const float d = fma(inv, fma(dy, jn, kn), eh - oh) * right;
                    finite = finite && isfinite(a) && isfinite(b) && isfinite(c) && isfinite(d);
                    if (fifth) {
                        // The same cardinal-polynomial identity, from w3. A
                        // fifth moment can overflow while the others stay finite.
                        five[node] = fma(-inv * fma(dx, fn, gn), left * left * left, b);
                        five[N - 1 - node] = fma(inv * fma(dy, fn, gn), right * right * right, d);
                        finite = finite && isfinite(five[node]) && isfinite(five[N - 1 - node]);
                    }
                    one[node] = a;
                    three[node] = b;
                    one[N - 1 - node] = c;
                    three[N - 1 - node] = d;
                }
                if (!finite) status = 3;
            }
            info[slot] = status;
            const float nan = as_type<float>(0x7fc00000u);
            for (int node = 0; node < N; ++node) {
                w1[out + uint(node)] = status ? nan : one[node];
                w3[out + uint(node)] = status ? nan : three[node];
                if (fifth) w5[out + uint(node)] = status ? nan : five[node];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// output is the kernel's last buffer arguments, w is what weights takes for them.
#define WEIGHTS_KERNEL(name, order, fifth, output, w)                                                      \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *levels [[buffer(1)]],      \
                     const device float2 *roots [[buffer(2)]], const device float *gl [[buffer(3)]],       \
                     const device float *leg [[buffer(4)]], output,                                        \
                     uint patch [[threadgroup_position_in_grid]], uint self [[thread_index_in_threadgroup]]) \
    {                                                                                                      \
        threadgroup ushort tasks[3 * BATCH];                                                               \
        threadgroup atomic_int used;                                                                       \
        weights<order, fifth>(offsets, levels, roots, gl, leg, w, patch, int(self), tasks, &used);        \
    }

#define THIRD device float *w1 [[buffer(5)]], device float *w3 [[buffer(6)]], device int *info [[buffer(7)]]
#define FIFTH                                                                                              \
    device float *w1 [[buffer(5)]], device float *w3 [[buffer(6)]], device float *w5 [[buffer(7)]],        \
        device int *info [[buffer(8)]]
#define COMMA ,

WEIGHTS_KERNEL(weights16, 16, false, THIRD, w1 COMMA w3 COMMA nullptr COMMA info)
WEIGHTS_KERNEL(weights24, 24, false, THIRD, w1 COMMA w3 COMMA nullptr COMMA info)
WEIGHTS_KERNEL(weights16_5, 16, true, FIFTH, w1 COMMA w3 COMMA w5 COMMA info)
WEIGHTS_KERNEL(weights24_5, 24, true, FIFTH, w1 COMMA w3 COMMA w5 COMMA info)
