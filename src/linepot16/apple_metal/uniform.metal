// Uniform-refinement line weights of triangular patches in float pairs, one
// source patch per threadgroup, after src/linux_cuda/uniform.cu. A target-edge
// pair at level 0-3 is one job: with the level's refined nodes s_k, weights
// wt_k and interpolation rows p(k,:),
//   w1(j) = r_j sum_k p(k,j) wt_k / |s_k - x|,
//   w3(j) = r_j^3 sum_k p(k,j) wt_k / |s_k - x|^3,
// r_j the distance from the target x to base node j. Eight lanes of a SIMD
// group share a job: each forms the two inverse powers at one node of a tile
// of eight, the group exchanges them in registers, and each lane adds the tile
// to its order/8 columns of P. Level 4 belongs to the singularity swap and is
// left alone. With fifth the kernel also forms
//   w5(j) = r_j^5 sum_k p(k,j) wt_k / |s_k - x|^5
// (linepot16_cuda_uniform5_r64), for the DLP's target gradient.
//
// Metal has no double. A value is two floats, high then low, about 48 bits.
// Compile in the safe math mode: the error terms vanish if the compiler
// reassociates them. The host supplies THREADS (threads in a threadgroup, a
// multiple of 32) and BATCH (targets per pass over the queues).
#include <metal_stdlib>
using namespace metal;

constant int width = 8;  // lanes that share one job
constant int lanes = 32; // threads in a SIMD group
constant int rows_per_node = 29; // 1 + 4 + 8 + 16 refined nodes per base node

// One value in two floats, high then low.
struct Pair {
    float h, l;
};

struct Vector {
    Pair x, y, z;
};

static inline Pair quick(float a, float b)
{
    const float s = a + b;
    return Pair{s, b - (s - a)};
}

static inline Pair sum(float a, float b)
{
    const float s = a + b, v = s - a;
    return Pair{s, (a - (s - v)) + (b - v)};
}

static inline Pair prod(float a, float b)
{
    const float p = a * b;
    return Pair{p, fma(a, b, -p)};
}

// a - b to a few units in the 48th bit of the difference itself, however
// much cancels: a target can be much closer to a node than to the frame's
// origin.
static inline Pair operator-(Pair a, Pair b)
{
    Pair s = sum(a.h, -b.h);
    const Pair t = sum(a.l, -b.l);
    s = quick(s.h, s.l + t.h);
    return quick(s.h, s.l + t.l);
}

// a + b to a few units in the 48th bit of the larger term.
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

static inline Pair load(const device float2 *p)
{
    const float2 v = *p;
    return Pair{v.x, v.y};
}

static inline Vector point(const device float2 *p)
{
    return Vector{load(p), load(p + 1), load(p + 2)};
}

// s + a b for a running sum s whose low part the caller folds back. The
// rounding errors of the product and of the high sum and the two cross terms
// are added to each other first: only the last addition rounds at the size of
// the running low part.
static inline Pair accumulate(Pair s, Pair a, Pair b)
{
    const float p = a.h * b.h, t = s.h + p, v = t - s.h;
    const float small = (fma(a.h, b.h, -p) + ((s.h - (t - v)) + (p - v))) + fma(a.h, b.l, a.l * b.h);
    return Pair{t, s.l + small};
}

// |b - a|^2: the sum of the high parts of the three exact squares is exact.
static inline Pair distance2(Vector a, Vector b)
{
    const Pair x = b.x - a.x, y = b.y - a.y, z = b.z - a.z;
    const Pair p = prod(x.h, x.h), q = prod(y.h, y.h), r = prod(z.h, z.h);
    const Pair s = sum(p.h, q.h), t = sum(s.h, r.h);
    return quick(t.h, fma(2.0f, fma(x.h, x.l, fma(y.h, y.l, z.h * z.l)), ((p.l + q.l) + r.l) + (s.l + t.l)));
}

// a^(-1/2). With u the FP32 reciprocal root and h = 1 - a u^2,
// a^(-1/2) = u (1 + h/2 + 3h^2/8) up to h^3.
static inline Pair inverse_root(Pair a)
{
    const float u = fast::rsqrt(a.h);
    const Pair u2 = prod(u, u), w = prod(a.h, u2.h);
    const float h = (1.0f - w.h) - (w.l + fma(a.h, u2.l, a.l * u2.h));
    return quick(u, u * h * (0.5f + 0.375f * h));
}

template <int order, bool fifth>
static void weights(const device int *offsets, const device float2 *tx, const device float2 *sxbd,
                    const device float2 *wparam, const device float2 *p, const device int *levels,
                    device float2 *w1, device float2 *w3, device float2 *w5, uint patch, int self, int simd, int lane,
                    threadgroup ushort *tasks, threadgroup atomic_int *used, threadgroup uint *flags)
{
    const int start = offsets[patch], count = offsets[patch + 1] - start;
    if (count <= 0) return;
    const int q = rows_per_node * order, cols = order / width;
    const int member = lane % width, slot = simd * (lanes / width) + lane / width;
    // With the identity as P's block of the base nodes, a level-0 job has
    // r_j = |s_j - x| and every weight is wt, as linepot16_line3_identity.
    bool same = true;
    for (int u = self; u < order * order; u += THREADS) {
        const int col = u / order, row = u - col * order;
        const float2 v = p[col * q + row];
        same = same && v.x == (row == col ? 1.0f : 0.0f) && v.y == 0.0f;
    }
    const uint all = simd_and(uint(same));
    if (lane == 0) flags[simd] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool identity = true;
    for (int g = 0; g < THREADS / lanes; ++g) identity = identity && flags[g] != 0;

    for (int base = 0; base < count; base += BATCH) {
        if (self < 4) atomic_store_explicit(used + self, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int size = min(BATCH, count - base);
        const uint first_out = 3 * uint(start + base);
        for (int u = self; u < 3 * size; u += THREADS) {
            const uint out = first_out + uint(u);
            const int l = levels[out];
            if (l == 0 && identity) {
                for (int j = 0; j < order; ++j) {
                    const float2 v = wparam[j];
                    w1[out * uint(order) + j] = v;
                    w3[out * uint(order) + j] = v;
                    if (fifth) w5[out * uint(order) + j] = v;
                }
            } else if (l >= 0 && l < 4) {
                tasks[l * 3 * BATCH + atomic_fetch_add_explicit(used + l, 1, memory_order_relaxed)] = ushort(u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int queued[4];
        for (int l = 0; l < 4; ++l) queued[l] = atomic_load_explicit(used + l, memory_order_relaxed);
        for (int l = 3; l >= 0; --l) {
            // Level l has order (1, 4, 8, 16) nodes after order (0, 1, 5, 13).
            const int nodes = l ? order * (2 << l) : order, begin = l ? order * ((2 << l) - 3) : 0;
            const threadgroup ushort *queue = tasks + l * 3 * BATCH;
            for (int first = 0; first < queued[l]; first += THREADS / width) {
                // A SIMD group runs one loop: its lanes past the queue repeat
                // the last job and store nothing.
                if (first + simd * (lanes / width) >= queued[l]) continue;
                const int id = first + slot, task = queue[min(id, queued[l] - 1)], e = task % 3;
                const Vector t = point(tx + 3 * (uint(start + base) + uint(task / 3)));
                const device float2 *edge = sxbd + 3 * uint(q) * (3 * patch + uint(e));
                Pair a[order / width], b[order / width], f[order / width];
                for (int c = 0; c < cols; ++c) a[c] = b[c] = f[c] = Pair{0, 0};
                for (int k = begin; k < begin + nodes; k += width) {
                    const Pair inv = inverse_root(distance2(point(edge + 3 * (k + member)), t));
                    const Pair square = inv * inv, one = load(wparam + k + member) * inv, three = one * square;
                    const Pair five = fifth ? three * square : Pair{0, 0};
                    const float4 mine = float4(one.h, one.l, three.h, three.l);
                    const float2 more = float2(five.h, five.l);
                    // A tile sums on its own: a step's rounding is of the
                    // size of the sum it adds to, and a job's running sum
                    // can be far larger than the tile's terms.
                    Pair ta[order / width], tb[order / width], tf[order / width];
                    for (int c = 0; c < cols; ++c) ta[c] = tb[c] = tf[c] = Pair{0, 0};
                    for (int j = 0; j < width; ++j) {
                        const float4 v = simd_shuffle(mine, ushort(lane - member + j));
                        const Pair k1 = Pair{v.x, v.y}, k3 = Pair{v.z, v.w};
                        Pair k5 = Pair{0, 0};
                        if (fifth) {
                            const float2 u = simd_shuffle(more, ushort(lane - member + j));
                            k5 = Pair{u.x, u.y};
                        }
                        for (int c = 0; c < cols; ++c) {
                            const Pair coeff = load(p + (member + width * c) * q + k + j);
                            ta[c] = accumulate(ta[c], coeff, k1);
                            tb[c] = accumulate(tb[c], coeff, k3);
                            if (fifth) tf[c] = accumulate(tf[c], coeff, k5);
                        }
                    }
                    for (int c = 0; c < cols; ++c) {
                        a[c] = a[c] + quick(ta[c].h, ta[c].l);
                        b[c] = b[c] + quick(tb[c].h, tb[c].l);
                        if (fifth) f[c] = f[c] + quick(tf[c].h, tf[c].l);
                    }
                }
                if (id >= queued[l]) continue;
                const uint out = (first_out + uint(task)) * uint(order);
                for (int c = 0; c < cols; ++c) {
                    const int j = member + width * c;
                    const Pair r2 = distance2(point(edge + 3 * j), t), r = r2 * inverse_root(r2);
                    const Pair cube = r * r2, one = a[c] * r, three = b[c] * cube;
                    w1[out + j] = float2(one.h, one.l);
                    w3[out + j] = float2(three.h, three.l);
                    if (fifth) {
                        const Pair five = f[c] * (cube * r2);
                        w5[out + j] = float2(five.h, five.l);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// output is the kernel's last buffer arguments, w is what weights takes for them.
#define UNIFORM_KERNEL(name, order, fifth, output, w)                                                    \
    kernel void name(const device int *offsets [[buffer(0)]], const device float2 *tx [[buffer(1)]],     \
                     const device float2 *sxbd [[buffer(2)]], const device float2 *wparam [[buffer(3)]], \
                     const device float2 *p [[buffer(4)]], const device int *levels [[buffer(5)]], output, \
                     uint patch [[threadgroup_position_in_grid]], uint self [[thread_index_in_threadgroup]], \
                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
    {                                                                                                    \
        threadgroup ushort tasks[4 * 3 * BATCH];                                                         \
        threadgroup atomic_int used[4];                                                                  \
        threadgroup uint flags[THREADS / lanes];                                                         \
        weights<order, fifth>(offsets, tx, sxbd, wparam, p, levels, w, patch, int(self), int(simd),      \
                              int(lane), tasks, used, flags);                                            \
    }

#define THIRD device float2 *w1 [[buffer(6)]], device float2 *w3 [[buffer(7)]]
#define FIFTH THIRD, device float2 *w5 [[buffer(8)]]
#define COMMA ,

UNIFORM_KERNEL(uniform16, 16, false, THIRD, w1 COMMA w3 COMMA nullptr)
UNIFORM_KERNEL(uniform24, 24, false, THIRD, w1 COMMA w3 COMMA nullptr)
UNIFORM_KERNEL(uniform16_5, 16, true, FIFTH, w1 COMMA w3 COMMA w5)
UNIFORM_KERNEL(uniform24_5, 24, true, FIFTH, w1 COMMA w3 COMMA w5)
