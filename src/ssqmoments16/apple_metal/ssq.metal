// Singularity-swap line weights of triangular patches, one source patch per
// threadgroup and one thread per level-4 target-edge pair, after
// src/linux_cuda/ssq_fp32.cu. With z = a + ib the root of the pair's squared
// distance and r(t) = |t - z|, on the Gauss nodes t_j with Lagrange
// polynomials L_j,
//   w1(j) = r(t_j) int L_j/r dt,   w3(j) = r(t_j)^3 int L_j/r^3 dt
// over [-1,1]. The Legendre moments H_k = int P_k/r give the first,
//   S_j = sum_k (k+1/2) w_j P_k(t_j) H_k,   w1(j) = r(t_j) S_j,
// and, since r(t)^2 - r(t_j)^2 = (t - t_j)(t + t_j - 2a) and
// L_j = P_N/((t - t_j) P_N'(t_j)), the second needs only two more moments,
// J_N = int P_N/r^3 and K_N = int (t-a) P_N/r^3:
//   int L_j/r^3 = (S_j - (K_N + (t_j - a) J_N)/P_N'(t_j))/r(t_j)^2.
// Two things keep this accurate when the root is beside a node and close to
// the real axis, where int 1/r^3 = J_0 is of size 2/b^2:
//   J_N = P_N(a) J_0 + int (P_N(t) - P_N(a))/r^3: the second term obeys J's
//     recurrence from zero and stays small, and P_N(a) is the product over
//     its roots, which keeps its relative accuracy where it nearly vanishes;
//   the identity holds for the exact roots of P_N, and an FP64 node is up to
//     1e-16 from one, so t_j above is the exact root and only the final
//     r(t_j)^3 is the distance to the FP64 node, where the geometry is
//     sampled.
// With fifth (ssq16_cuda_weights5_r64) there is also
//   w5(j) = r(t_j)^5 int L_j/r^5 dt.
// The same identity once more needs F_N = int P_N/r^5 and
// G_N = int (t-a) P_N/r^5:
//   int L_j/r^5 = (int L_j/r^3 - (G_N + (t_j - a) F_N)/P_N'(t_j))/r(t_j)^2,
// and F_N = P_N(a) F_0 + int (P_N(t) - P_N(a))/r^5 as J_N above, int 1/r^5 =
// F_0 being of size 4/(3 b^4).
// Levels 0-3 belong to the uniform refinement and are left alone.
//
// Metal has no double. A value is two floats, high then low, about 48 bits.
// The moment recurrences lose up to 14 bits and the sums over k cancel up to
// 10, so both run in three floats, about 72 bits, and each weight is rounded
// to a pair at the end. Compile in the safe math mode: the error terms vanish
// if the compiler reassociates them. The host supplies THREADS (threads in a
// threadgroup) and BATCH (targets per pass over the queue).
#include <metal_stdlib>
using namespace metal;

// The square of a small offset leaves the float range, so a length that is
// squared carries 2^40 until its root is taken.
constant float up = 1099511627776.0f, down = 9.094947017729282e-13f;

// One value in two floats, high then low, and in three.
struct Pair {
    float h, l;
};

struct Triple {
    float h, m, l;
};

// |a| >= |b| or a == 0
static inline Pair quick(float a, float b)
{
    const float s = a + b;
    return Pair{s, b - (s - a)};
}

static inline Pair sum(float a, float b)
{
    const float s = a + b, d = s - a;
    return Pair{s, (a - (s - d)) + (b - d)};
}

static inline Pair prod(float a, float b)
{
    const float p = a * b;
    return Pair{p, fma(a, b, -p)};
}

static inline Pair operator+(Pair a, Pair b)
{
    const Pair s = sum(a.h, b.h);
    return quick(s.h, s.l + (a.l + b.l));
}

static inline Pair operator*(Pair a, Pair b)
{
    const Pair p = prod(a.h, b.h);
    return quick(p.h, p.l + fma(a.h, b.l, a.l * b.h));
}

static inline Pair operator/(Pair a, Pair b)
{
    const float q = a.h / b.h;
    const Pair p = prod(q, b.h);
    return quick(q, (((a.h - p.h) - p.l) + a.l - q * b.l) / b.h);
}

static inline Pair root(Pair a)
{
    const float s = sqrt(a.h);
    return quick(s, (fma(-s, s, a.h) + a.l) / (2.0f * s));
}

static inline Triple tidy(float a, float b, float c)
{
    const Pair s = sum(b, c), t = sum(a, s.h), u = sum(t.l, s.l);
    return Triple{t.h, u.h, u.l};
}

static inline Triple operator-(Triple a) { return Triple{-a.h, -a.m, -a.l}; }

static inline Triple operator+(Triple x, Triple y)
{
    const Pair a = sum(x.h, y.h), b = sum(x.m, y.m), c = sum(a.l, b.h);
    return tidy(a.h, c.h, c.l + b.l + (x.l + y.l));
}

static inline Triple operator-(Triple x, Triple y) { return x + (-y); }

static inline Triple operator*(Triple x, Triple y)
{
    const Pair a = prod(x.h, y.h), b = prod(x.h, y.m), c = prod(x.m, y.h);
    const Pair d = sum(b.h, c.h), e = sum(a.l, d.h);
    return tidy(a.h, e.h, fma(x.h, y.l, fma(x.m, y.m, x.l * y.h)) + (b.l + c.l) + (d.l + e.l));
}

static inline Triple operator*(float x, Triple y)
{
    const Pair a = prod(x, y.h), b = prod(x, y.m), c = sum(a.l, b.h);
    return tidy(a.h, c.h, fma(x, y.l, b.l) + c.l);
}

static inline Triple operator/(Triple x, Triple y)
{
    const float q0 = x.h / y.h;
    Triple r = x - q0 * y;
    const float q1 = r.h / y.h;
    r = r - q1 * y;
    return tidy(q0, q1, r.h / y.h);
}

static inline Triple operator/(Triple x, float y) { return x / Triple{y, 0, 0}; }

static inline Triple root(Triple x)
{
    const float s = sqrt(x.h), step = 0.5f / s;
    const Pair p = prod(s, s);
    Triple r = x - Triple{p.h, p.l, 0};
    const Triple t = tidy(s, r.h * step, 0);
    r = x - t * t;
    return t + Triple{r.h * step, 0, 0};
}

// Positive normal x. x = 2^e m with m in [1/sqrt 2, sqrt 2), then
// log m = 2 atanh((m-1)/(m+1)) through the 29th power: the tail is below
// 2^-75 of the sum. The late terms need fewer bits.
static inline Triple logarithm(Triple x)
{
    const Triple ln2 = Triple{0.693147182f, -1.90465421e-09f, -8.78318374e-17f}, one = Triple{1, 0, 0};
    const uint bits = as_type<uint>(x.h);
    const int e = int(bits >> 23) - 127 + int((bits & 0x7fffffu) >= 0x3504f3u);
    const float scale = as_type<float>(uint(127 - e) << 23);
    const Triple m = Triple{x.h * scale, x.m * scale, x.l * scale};
    const Triple t = (m - one) / (m + one), u = t * t;
    float tail = 1.0f / 29;
    for (int k = 27; k >= 21; k -= 2) tail = fma(tail, u.h, 1.0f / float(k));
    Pair p = Pair{tail, 0};
    const Pair v = Pair{u.h, u.m};
    for (int k = 19; k >= 11; k -= 2) {
        const float r = 1.0f / float(k);
        p = Pair{r, r * fma(-r, float(k), 1.0f)} + v * p;
    }
    Triple q = Triple{p.h, p.l, 0};
    for (int k = 9; k >= 1; k -= 2) q = one / float(k) + u * q;
    return float(e) * ln2 + 2.0f * (t * q);
}

// int_s^inf dt/(t^2 + b^2)^(5/2) with r = sqrt(s^2 + b^2) >= s >= 0. The
// factors are taken one at a time: r^3 (r+s)^2 leaves the float range before
// the quotient does.
static inline Triple tail5(Triple r, Triple s)
{
    const Triple one = Triple{1, 0, 0}, third = Triple{0x1.555556p-2f, -0x1.555556p-27f, 0x1.555556p-52f};
    const Triple q = one / r, w = one / (r + s);
    return third * ((((2.0f * r + s) * q) * q) * q * w * w);
}

// H_k = int P_k/r for k < N, J_N = int P_N/r^3 and K_N = int (t-a) P_N/r^3
// over [-1,1], r = |t - (a + ib)|, given P_N(a). With D_p = int P_p'/r:
// integrating (r P_p)' gives the H recurrence, P_{p+1}' = (2p+1) P_p +
// P_{p-1}' advances D, Bonnet's recurrence advances int (P_p(t) - P_p(a))/r^3
// through int t P_p/r^3 = a J_p + K_p, and K_p = D_p - [P_p/r] by parts.
// Returns 3 when the logarithm's argument leaves the float range: |b| below
// about 2e-19.
//
// With fifth also F_N = int P_N/r^5 and G_N = int (t-a) P_N/r^5. By parts
// G_p = (E_p - [P_p/r^3])/3 with E_p = int P_p'/r^3, which advances with the
// whole J_p = P_p(a) J_0 + int (P_p(t) - P_p(a))/r^3 as D does with H, P_p(a)
// by Bonnet's recurrence. That recurrence also advances
// int (P_p(t) - P_p(a))/r^5 from zero through G_p. A fifth moment leaves the
// float range for |b| below about 3e-10, and is then not finite.
template <int N, bool fifth>
static inline int moments(Pair root_a, Pair root_b, Triple value, thread Triple *H, thread Triple &JN,
                          thread Triple &KN, thread Triple &FN, thread Triple &GN)
{
    const Triple a = Triple{root_a.h, root_a.l, 0}, b = Triple{root_b.h, root_b.l, 0}, one = Triple{1, 0, 0};
    const Triple left = one + a, right = one - a, c = a * a + b * b;
    const Triple wide = (up * b) * (up * b), far = up * left, close = up * right;
    const Triple u = down * root(far * far + wide), v = down * root(close * close + wide);
    const bool positive = a.h >= 0;
    const Triple outer = (positive ? left : right) + (positive ? u : v);
    const Triple gap = positive ? right : left, near = positive ? v : u;
    // Between the ends, near - gap cancels: (near + gap)/b^2 is its inverse.
    const Triple ratio = gap.h > 0 ? ((outer * (near + gap)) / b) / b : outer / (near - gap);
    if (!(ratio.h >= 1 && ratio.h < 8.5070592e37f)) return 3;
    const Triple both = u + v, diff = (-4.0f * a) / both, uv = u * v;
    Triple h = logarithm(ratio);
    // int 1/r^3. Beyond an end its two endpoint terms cancel; their sum is
    // the first quotient, whose denominator adds terms of one sign.
    const Triple j0 = gap.h < 0 ? (4.0f * a) / (uv * (left * v - right * u))
                                : (((left * v + right * u) / uv) / b) / b;
    Triple k = diff / uv, j = Triple{0, 0, 0}, hp = j, jp = j, d0 = j, d1 = j;
    const Triple even = k, odd = -(both / uv), one_c = one + c, two_a = 2.0f * a;
    const Triple third = Triple{0x1.555556p-2f, -0x1.555556p-27f, 0x1.555556p-52f};
    // int 1/r^5, G_0 and the two endpoint terms of G, the part of F that
    // starts from zero, E_{p-1} and E_p, and P_{p-1}(a) and P_p(a)
    Triple f0 = j, g = j, end_even = j, end_odd = j, part = j, part_p = j, e0 = j, e1 = j, lp = j, l = one;
    if (fifth) {
        const Triple ru = one / u, rv = one / v, iu = ru * ru * ru, iv = rv * rv * rv;
        // Within the ends the terms have one sign. Beyond one the integral is
        // the difference of two tails, the far one much the smaller.
        f0 = gap.h > 0 ? ((third * (left * iu + right * iv + 2.0f * j0)) / b) / b
                       : tail5(near, -gap) - tail5(positive ? u : v, positive ? left : right);
        // 1/u^3 - 1/v^3 from 1/u - 1/v, which diff holds without cancellation.
        end_even = even * (ru * ru + ru * rv + rv * rv);
        end_odd = -(iu + iv);
        g = third * end_even;
    }
    for (int p = 0; p < N; ++p) {
        H[p] = h;
        const float f = float(2 * p + 1);
        if (fifth) {
            const Triple next = (f * (a * part + g) - float(p) * part_p) / float(p + 1);
            const Triple en = f * (j + l * j0) + e0;
            e0 = e1;
            e1 = en;
            g = third * (en + (p % 2 ? end_even : end_odd));
            part_p = part;
            part = next;
            const Triple ln = (f * (a * l) - float(p) * lp) / float(p + 1);
            lp = l;
            l = ln;
        }
        const Triple rhs = (p % 2 ? both : diff) + f * (a * h) + two_a * d0 - one_c * d1;
        const Triple hn = (f * rhs + float(p * p) * hp) / float((p + 1) * (p + 1));
        const Triple dn = f * h + d0;
        d0 = d1;
        d1 = dn;
        const Triple jn = (f * (a * j + k) - float(p) * jp) / float(p + 1);
        k = dn + (p % 2 ? even : odd);
        hp = h;
        h = hn;
        jp = j;
        j = jn;
    }
    JN = j + value * j0;
    KN = k;
    FN = part + value * f0;
    GN = g;
    return 0;
}

static inline Triple load(const device float *x) { return Triple{x[0], x[1], x[2]}; }

// table, for nodes j < N/2 where it is per node (the mirror node shares the
// even degrees and negates the odd ones): the FP64 nodes gl(3,N); the FP64
// node less the exact one (2,N/2); the leading coefficient of P_N (3);
// 1/P_N'(t_j) (3,N/2); (k+1/2) w_j P_k(t_j) (3,N/2,N).
template <int N, bool fifth>
static void weights(const device int *offsets, const device int *levels, const device float4 *roots,
                    const device float *table, device float2 *w1, device float2 *w3, device float2 *w5,
                    device int *info, uint patch, int self, threadgroup ushort *tasks, threadgroup atomic_int *used)
{
    const int start = offsets[patch], count = offsets[patch + 1] - start;
    if (count <= 0) return;
    const device float *gl = table, *shift = gl + 3 * N, *lead = shift + N, *inverse = lead + 3;
    const device float *leg = inverse + 3 * (N / 2);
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
            const float4 z = roots[slot];
            const Pair a = Pair{z.x, z.y}, b = z.z < 0 ? Pair{-z.z, -z.w} : Pair{z.z, z.w};
            const bool within = fabs(a.h) < 1 || (fabs(a.h) == 1 && (a.h > 0 ? a.l : -a.l) <= 0);
            int status = 1;
            if (isfinite(a.h) && isfinite(a.l) && isfinite(b.h) && isfinite(b.l)) status = b.h == 0 && within ? 2 : 0;
            // Offsets of the FP64 nodes from a, times 2^40, and of the exact
            // ones, and P_N(a) from the latter. N is even.
            const Triple centre = Triple{a.h, a.l, 0};
            Pair plain[N];
            Triple exact[N], H[N], JN, KN, FN, GN, value = load(lead);
            for (int node = 0; node < N; ++node) {
                const int j = min(node, N - 1 - node);
                const float sign = node < N / 2 ? -1.0f : 1.0f;
                const Triple offset = load(gl + 3 * node) - centre;
                plain[node] = Pair{up * offset.h, up * (offset.m + offset.l)};
                exact[node] = offset + Triple{sign * shift[2 * j], sign * shift[2 * j + 1], 0};
                value = value * exact[node];
            }
            if (status == 0) status = moments<N, fifth>(a, b, value, H, JN, KN, FN, GN);
            if (status == 0) {
                const Pair large = Pair{up * b.h, up * b.l}, wide = large * large;
                const Triple height = Triple{b.h, b.l, 0}, square = height * height;
                bool finite = true;
                for (int j = 0; j < N / 2; ++j) {
                    Triple even = Triple{0, 0, 0}, odd = even;
                    for (int k = 0; k < N; k += 2) {
                        even = even + load(leg + 3 * (j + (N / 2) * k)) * H[k];
                        odd = odd + load(leg + 3 * (j + (N / 2) * (k + 1))) * H[k + 1];
                    }
                    const Triple slope = load(inverse + 3 * j);
                    for (int side = 0; side < 2; ++side) {
                        const int node = side ? N - 1 - j : j;
                        const Triple delta = exact[node];
                        const Pair scaled = Pair{up * delta.h, up * (delta.m + delta.l)};
                        const Pair fp64 = plain[node] * plain[node] + wide, length = root(fp64);
                        const Pair r = Pair{down * length.h, down * length.l};
                        const Triple s = side ? even - odd : even + odd;
                        // The mirror's 1/P_N' has the other sign.
                        const Triple tail = slope * (KN + delta * JN);
                        const Triple bracket = side ? s + tail : s - tail;
                        // The FP64 node's squared distance over the exact one's.
                        const Pair ratio = fp64 / (scaled * scaled + wide);
                        const Pair one = Pair{s.h, s.m + s.l} * r;
                        const Pair three = Pair{bracket.h, bracket.m + bracket.l} * r * ratio;
                        finite = finite && isfinite(one.h) && isfinite(one.l) && isfinite(three.h) && isfinite(three.l);
                        w1[out + uint(node)] = float2(one.h, one.l);
                        w3[out + uint(node)] = float2(three.h, three.l);
                        if (fifth) {
                            // r(t_j)^4 int L_j/r^5 at the exact node
                            const Triple more = (delta * delta + square) * (slope * (GN + delta * FN));
                            const Triple inner = side ? bracket + more : bracket - more;
                            const Pair five = Pair{inner.h, inner.m + inner.l} * r * ratio * ratio;
                            finite = finite && isfinite(five.h) && isfinite(five.l);
                            w5[out + uint(node)] = float2(five.h, five.l);
                        }
                    }
                }
                if (!finite) status = 3;
            }
            info[slot] = status;
            if (status) {
                const float2 nan = float2(as_type<float>(0x7fc00000u));
                for (int node = 0; node < N; ++node) {
                    w1[out + uint(node)] = w3[out + uint(node)] = nan;
                    if (fifth) w5[out + uint(node)] = nan;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// output is the kernel's last buffer arguments, w is what weights takes for them.
#define WEIGHTS_KERNEL(name, order, fifth, output, w)                                                      \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *levels [[buffer(1)]],      \
                     const device float4 *roots [[buffer(2)]], const device float *table [[buffer(3)]],    \
                     output, uint patch [[threadgroup_position_in_grid]],                                  \
                     uint self [[thread_index_in_threadgroup]])                                            \
    {                                                                                                      \
        threadgroup ushort tasks[3 * BATCH];                                                               \
        threadgroup atomic_int used;                                                                       \
        weights<order, fifth>(offsets, levels, roots, table, w, patch, int(self), tasks, &used);          \
    }

#define THIRD device float2 *w1 [[buffer(4)]], device float2 *w3 [[buffer(5)]], device int *info [[buffer(6)]]
#define FIFTH                                                                                              \
    device float2 *w1 [[buffer(4)]], device float2 *w3 [[buffer(5)]], device float2 *w5 [[buffer(6)]],     \
        device int *info [[buffer(7)]]
#define COMMA ,

WEIGHTS_KERNEL(weights16, 16, false, THIRD, w1 COMMA w3 COMMA nullptr COMMA info)
WEIGHTS_KERNEL(weights24, 24, false, THIRD, w1 COMMA w3 COMMA nullptr COMMA info)
WEIGHTS_KERNEL(weights16_5, 16, true, FIFTH, w1 COMMA w3 COMMA w5 COMMA info)
WEIGHTS_KERNEL(weights24_5, 24, true, FIFTH, w1 COMMA w3 COMMA w5 COMMA info)
