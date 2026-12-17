#include "linepot16_cuda.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace {
// One pass covers this sphere's largest patch. Larger patches repeat
// the queue loop without repacking geometry.
constexpr int batch = 416;
constexpr int lanes = 4;
constexpr int groups = 32 / lanes;

__device__ __forceinline__ float distance_squared(float4 point, float3 target) {
    float x = point.x - target.x, y = point.y - target.y, z = point.z - target.z;
    return fmaf(x, x, fmaf(y, y, z * z));
}

// Each four-lane group evaluates Jobs edge-target pairs. Share each
// coefficient across the pairs and both powers. Each lane owns N/4 outputs.
template <int N, int Jobs, bool fifth>
__device__ __forceinline__ void project(int lane, int begin, int count, const float4 *edge[Jobs],
                                        float3 target[Jobs], bool valid[Jobs], size_t ids[Jobs],
                                        const float *pt, float *out1, float *out3, float *out5) {
    constexpr int cols = N / lanes;
    constexpr int width = N == 16 ? 4 : 2;
    using Vec = std::conditional_t<width == 4, float4, float2>;
    float a[Jobs][cols] = {}, b[Jobs][cols] = {}, f[Jobs][cols] = {};
    constexpr unsigned group_mask = (1u << lanes) - 1;
    const unsigned mask = group_mask << (threadIdx.x % 32 - lane);

    // Four lanes advance K by four. Cover 64 (GL16) or 48 (GL24)
    // refined nodes per unrolled group, with no change to the FMA order.
    constexpr int k_unroll = N == 16 ? 16 : 12;
#pragma unroll k_unroll
    for (int k = begin; k < begin + count; k += lanes) {
        float one[Jobs], three[Jobs], five[Jobs];
#pragma unroll
        for (int z = 0; z < Jobs; ++z) {
            float4 node = edge[z][k + lane];
            float inv = rsqrtf(distance_squared(node, target[z]));
            one[z] = node.w * inv;
            three[z] = one[z] * (inv * inv);
            if constexpr (fifth) five[z] = three[z] * (inv * inv);
        }
#pragma unroll
        for (int j = 0; j < lanes; ++j) {
            float x[Jobs], y[Jobs], r5[Jobs];
#pragma unroll
            for (int z = 0; z < Jobs; ++z) {
                x[z] = __shfl_sync(mask, one[z], j, lanes);
                y[z] = __shfl_sync(mask, three[z], j, lanes);
                if constexpr (fifth) r5[z] = __shfl_sync(mask, five[z], j, lanes);
            }
#pragma unroll
            for (int i = 0; i < cols; i += width) {
                int col = lane * width + lanes * i;
                Vec c = *reinterpret_cast<const Vec *>(pt + (k + j) * N + col);
#pragma unroll
                for (int v = 0; v < width; ++v) {
                    float coeff;
                    if constexpr (width == 4)
                        coeff = v == 0 ? c.x : v == 1 ? c.y : v == 2 ? c.z : c.w;
                    else
                        coeff = v == 0 ? c.x : c.y;
#pragma unroll
                    for (int z = 0; z < Jobs; ++z) {
                        a[z][i + v] = fmaf(coeff, x[z], a[z][i + v]);
                        b[z][i + v] = fmaf(coeff, y[z], b[z][i + v]);
                        if constexpr (fifth) f[z][i + v] = fmaf(coeff, r5[z], f[z][i + v]);
                    }
                }
            }
        }
    }

    // Undo the radial factors at the base nodes, storing a contiguous
    // vector per lane. All lanes took part in the shuffles above.
#pragma unroll
    for (int z = 0; z < Jobs; ++z) {
        if (!valid[z]) continue;
        float *w1 = out1 + ids[z], *w3 = out3 + ids[z];
#pragma unroll
        for (int i = 0; i < cols; i += width) {
            float r1[width], r3[width], r5[width];
            int col = lane * width + lanes * i;
#pragma unroll
            for (int v = 0; v < width; ++v) {
                float r2 = distance_squared(edge[z][col + v], target[z]);
                float r = r2 * rsqrtf(r2);
                r1[v] = a[z][i + v] * r;
                r3[v] = b[z][i + v] * (r * r2);
                if constexpr (fifth) r5[v] = f[z][i + v] * (r * r2 * r2);
            }
            if constexpr (width == 4) {
                *reinterpret_cast<float4 *>(w1 + col) = make_float4(r1[0], r1[1], r1[2], r1[3]);
                *reinterpret_cast<float4 *>(w3 + col) = make_float4(r3[0], r3[1], r3[2], r3[3]);
                if constexpr (fifth) *reinterpret_cast<float4 *>(out5 + ids[z] + col) = make_float4(r5[0], r5[1], r5[2], r5[3]);
            } else {
                *reinterpret_cast<float2 *>(w1 + col) = make_float2(r1[0], r1[1]);
                *reinterpret_cast<float2 *>(w3 + col) = make_float2(r3[0], r3[1]);
                if constexpr (fifth) *reinterpret_cast<float2 *>(out5 + ids[z] + col) = make_float2(r5[0], r5[1]);
            }
        }
    }
}

template <int N, int Jobs, int Threads, bool fifth>
__global__ void __launch_bounds__(Threads, 2)
    uniform_weights(const int *__restrict__ offsets, const float3 *__restrict__ tx,
                    const float3 *__restrict__ sxbd, const float *__restrict__ wt,
                    const float *__restrict__ pt, const int *__restrict__ levels,
                    float *__restrict__ w1, float *__restrict__ w3, float *__restrict__ w5) {
    constexpr int rows = 29 * N, warps = Threads / 32, tile = groups * Jobs;
    const int tid = threadIdx.x;
    const size_t start = offsets[blockIdx.x], end = offsets[blockIdx.x + 1];
    if (start == end) return;
    __shared__ float4 geom[3 * rows];
    __shared__ int sizes[4];
    __shared__ unsigned short queue[4][3 * batch];
    for (int i = tid; i < 3 * rows; i += Threads) {
        float3 v = sxbd[size_t(blockIdx.x) * 3 * rows + i];
        geom[i] = make_float4(v.x, v.y, v.z, wt[i % rows]);
    }
    bool different = false;
    for (int i = tid; i < N * N; i += Threads)
        different |= pt[i] != float(i / N == i % N);
    bool identity = !__syncthreads_or(different);
    for (size_t first = start; first < end; first += batch) {
        int pairs = min(int(end - first), batch);
        if (tid < 4) sizes[tid] = 0;
        __syncthreads();
        for (int j = tid; j < 3 * pairs; j += Threads) {
            int level = levels[3 * first + j];
            if (unsigned(level) < 4) queue[level][atomicAdd(&sizes[level], 1)] = j;
        }
        __syncthreads();
        int shift = 0;
        for (int level = 3; level >= 0; --level) {
            int begin = level == 3 ? 13 * N : level == 2 ? 5 * N : level == 1 ? N : 0;
            int count = level == 3 ? 16 * N : level == 2 ? 8 * N : level == 1 ? 4 * N : N;
            if (level == 0 && identity) {
                // Each identity job copies N/4 vectors to each output.
                constexpr int vectors = N / 4;
                for (int j = tid; j < sizes[level] * vectors; j += Threads) {
                    const int id = queue[level][j / vectors];
                    size_t dst = (3 * first + id) * vectors + j % vectors;
                    float4 weight = make_float4(wt[4 * (j % vectors)], wt[4 * (j % vectors) + 1],
                                                wt[4 * (j % vectors) + 2], wt[4 * (j % vectors) + 3]);
                    reinterpret_cast<float4 *>(w1)[dst] = weight;
                    reinterpret_cast<float4 *>(w3)[dst] = weight;
                    if constexpr (fifth) reinterpret_cast<float4 *>(w5)[dst] = weight;
                }
                continue;
            }
            // Continue round-robin scheduling across levels so that the
            // same warp does not always get the final partial tile.
            int raw = tid / 32 + shift;
            int warp = raw >= warps ? raw - warps : raw;
            int tiles = (sizes[level] + tile - 1) / tile;
            shift = (shift + warps - tiles % warps) % warps;
            for (int base = warp * tile; base < sizes[level]; base += warps * tile) {
                const float4 *edge[Jobs];
                float3 target[Jobs];
                bool valid[Jobs];
                size_t ids[Jobs];
#pragma unroll
                for (int z = 0; z < Jobs; ++z) {
                    int job = base + (tid % 32) / lanes + groups * z;
                    valid[z] = job < sizes[level];
                    int id = queue[level][valid[z] ? job : base];
                    edge[z] = geom + rows * (id % 3);
                    target[z] = tx[first + id / 3];
                    ids[z] = N * (3 * first + id);
                }
                project<N, Jobs, fifth>(tid % lanes, begin, count, edge, target, valid, ids, pt, w1, w3, w5);
            }
        }
        __syncthreads();
    }
}
} // namespace

template<bool fifth>
static int uniform32(int patches, int order, const int *offsets, const float *tx,
                                          const float *sxbd, const float *wparam, const float *pt,
                                          const int *levels, float *w1, float *w3, float *w5, void *stream) {
    if (patches < 0 || (order != 16 && order != 24)) return cudaErrorInvalidValue;
    if (!patches) return cudaSuccess;
    if (!offsets || !tx || !sxbd || !wparam || !pt || !levels || !w1 || !w3 || (fifth && !w5))
        return cudaErrorInvalidValue;
    auto bits = reinterpret_cast<uintptr_t>(pt) | reinterpret_cast<uintptr_t>(w1) |
                reinterpret_cast<uintptr_t>(w3) | reinterpret_cast<uintptr_t>(w5);
    if (bits & 15u) return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    auto targets = reinterpret_cast<const float3 *>(tx);
    auto edges = reinterpret_cast<const float3 *>(sxbd);
    // 32 jobs per warp at GL16 and 24 at GL24. Each thread holds
    // both powers for a 4 x 4 or 3 x 6 tile, respectively.
    if (order == 16)
        uniform_weights<16, 4, 128, fifth>
            <<<patches, 128, 0, s>>>(offsets, targets, edges, wparam, pt, levels, w1, w3, w5);
    else
        uniform_weights<24, 3, 192, fifth>
            <<<patches, 192, 0, s>>>(offsets, targets, edges, wparam, pt, levels, w1, w3, w5);
    return cudaGetLastError();
}

extern "C" int linepot16_cuda_uniform_r32(int patches, int order, const int *offsets, const float *tx,
                                          const float *sxbd, const float *wparam, const float *pt,
                                          const int *levels, float *w1, float *w3, void *stream) {
    return uniform32<false>(patches,order,offsets,tx,sxbd,wparam,pt,levels,w1,w3,nullptr,stream);
}

extern "C" int linepot16_cuda_uniform5_r32(int patches, int order, const int *offsets, const float *tx,
                                          const float *sxbd, const float *wparam, const float *pt,
                                          const int *levels, float *w1, float *w3, float *w5, void *stream) {
    return uniform32<true>(patches,order,offsets,tx,sxbd,wparam,pt,levels,w1,w3,w5,stream);
}
