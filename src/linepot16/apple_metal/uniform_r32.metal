// Uniform-refinement line weights of triangular patches in FP32, one source
// patch per threadgroup, after src/linux_cuda/uniform_fp32.cu
// (linepot16_cuda_uniform_r32, src/linux_cuda/fp32.md). A target-edge pair at
// level 0-3 is one job: with the level's refined nodes s_k, weights wt_k and
// the transposed interpolation table pt(:,k),
//   w1(j) = r_j sum_k pt(j,k) wt_k / |s_k - x|,
//   w3(j) = r_j^3 sum_k pt(j,k) wt_k / |s_k - x|^3,
// r_j the distance from the target x to base node j. Eight lanes of a SIMD
// group share a job: each forms the two inverse powers at one node of a tile
// of eight, the group exchanges them in registers, and each lane adds the
// tile to its order/8 columns in node order with FP32 FMAs. Level 4 belongs
// to the singularity swap and is left alone. With fifth the kernel also forms
//   w5(j) = r_j^5 sum_k pt(j,k) wt_k / |s_k - x|^5
// (linepot16_cuda_uniform5_r32), for the DLP's target gradient.
//
// The host supplies THREADS (threads in a threadgroup, a multiple of 32) and
// BATCH (targets per pass over the queues).
#include <metal_stdlib>
using namespace metal;

// Metal's safe math mode still fuses a*b+c into one rounding. Round every
// operation as written and fuse only where fma() says so, as the CUDA kernel
// does.
#pragma METAL fp contract(off)

constant int width = 8;  // lanes that share one job
constant int lanes = 32; // threads in a SIMD group
constant int rows_per_node = 29; // 1 + 4 + 8 + 16 refined nodes per base node

static inline float squared_distance(float3 point, float3 target)
{
    const float x = point.x - target.x, y = point.y - target.y, z = point.z - target.z;
    return fma(x, x, fma(y, y, z * z));
}

template <int order, bool fifth>
static void weights(const device int *offsets, const device packed_float3 *tx, const device packed_float3 *sxbd,
                    const device float *wparam, const device float *pt, const device int *levels,
                    device float *w1, device float *w3, device float *w5, uint patch, int self, int simd, int lane,
                    threadgroup ushort *tasks, threadgroup atomic_int *used, threadgroup uint *flags)
{
    const int start = offsets[patch], count = offsets[patch + 1] - start;
    if (count <= 0) return;
    const int q = rows_per_node * order, cols = order / width;
    const int member = lane % width, slot = simd * (lanes / width) + lane / width;
    // With the identity as the table's block of the base nodes, a level-0 job
    // has r_j = |s_j - x| and every weight is wt.
    bool same = true;
    for (int u = self; u < order * order; u += THREADS) same = same && pt[u] == (u / order == u % order ? 1.0f : 0.0f);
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
                    const float v = wparam[j];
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
                const float3 t = tx[uint(start + base) + uint(task / 3)];
                const device packed_float3 *edge = sxbd + uint(q) * (3 * patch + uint(e));
                float a[order / width], b[order / width], f[order / width];
                for (int c = 0; c < cols; ++c) a[c] = b[c] = f[c] = 0;
                for (int k = begin; k < begin + nodes; k += width) {
                    const float inv = rsqrt(squared_distance(edge[k + member], t));
                    const float one = wparam[k + member] * inv, three = one * (inv * inv);
                    const float3 mine = float3(one, three, fifth ? three * (inv * inv) : 0.0f);
                    for (int j = 0; j < width; ++j) {
                        const float3 v = simd_shuffle(mine, ushort(lane - member + j));
                        for (int c = 0; c < cols; ++c) {
                            const float coeff = pt[(k + j) * order + member + width * c];
                            a[c] = fma(coeff, v.x, a[c]);
                            b[c] = fma(coeff, v.y, b[c]);
                            if (fifth) f[c] = fma(coeff, v.z, f[c]);
                        }
                    }
                }
                if (id >= queued[l]) continue;
                // Undo the radial factors at the base nodes.
                const uint out = (first_out + uint(task)) * uint(order);
                for (int c = 0; c < cols; ++c) {
                    const int j = member + width * c;
                    const float r2 = squared_distance(edge[j], t), r = r2 * rsqrt(r2);
                    w1[out + j] = a[c] * r;
                    w3[out + j] = b[c] * (r * r2);
                    if (fifth) w5[out + j] = f[c] * (r * r2 * r2);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// output is the kernel's last buffer arguments, w is what weights takes for them.
#define UNIFORM_KERNEL(name, order, fifth, output, w)                                                    \
    kernel void name(const device int *offsets [[buffer(0)]], const device packed_float3 *tx [[buffer(1)]], \
                     const device packed_float3 *sxbd [[buffer(2)]], const device float *wparam [[buffer(3)]], \
                     const device float *pt [[buffer(4)]], const device int *levels [[buffer(5)]], output, \
                     uint patch [[threadgroup_position_in_grid]], uint self [[thread_index_in_threadgroup]], \
                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
    {                                                                                                    \
        threadgroup ushort tasks[4 * 3 * BATCH];                                                         \
        threadgroup atomic_int used[4];                                                                  \
        threadgroup uint flags[THREADS / lanes];                                                         \
        weights<order, fifth>(offsets, tx, sxbd, wparam, pt, levels, w, patch, int(self), int(simd),     \
                              int(lane), tasks, used, flags);                                            \
    }

#define THIRD device float *w1 [[buffer(6)]], device float *w3 [[buffer(7)]]
#define FIFTH THIRD, device float *w5 [[buffer(8)]]
#define COMMA ,

UNIFORM_KERNEL(uniform16, 16, false, THIRD, w1 COMMA w3 COMMA nullptr)
UNIFORM_KERNEL(uniform24, 24, false, THIRD, w1 COMMA w3 COMMA nullptr)
UNIFORM_KERNEL(uniform16_5, 16, true, FIFTH, w1 COMMA w3 COMMA w5)
UNIFORM_KERNEL(uniform24_5, 24, true, FIFTH, w1 COMMA w3 COMMA w5)
