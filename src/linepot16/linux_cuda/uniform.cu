#include "linepot16_cuda.h"
#include <cuda_runtime.h>

namespace {
// Bounded queues let each block handle arbitrary patch sizes in batches.
// One eight-lane group handles one edge and target. A warp works on four.
constexpr int chunk = 512;
constexpr int threads = 256;

__device__ __forceinline__ double norm2(double3 a, double3 b) {
    double x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
    return fma(x, x, fma(y, y, z * z));
}

// Group lanes share each refined-node distance while accumulating different
// columns of P. Keep both inverse powers in registers until the final scale.
template <int N, int Width, bool fifth>
__device__ __forceinline__ void project(int lane, int begin, int count, const double3 *edge,
                                        double3 target, const double *wt, const double *p, double *w1,
                                        double *w3, double *w5) {
    static_assert(Width == 8 && N % Width == 0);
    constexpr int cols = N / Width, rows = 29 * N;
    double a[cols] = {}, b[cols] = {}, c[cols] = {};
    // A final incomplete warp may have fewer than four active groups.
    unsigned mask = ((1u << Width) - 1u) << (threadIdx.x % 32 - lane);
    for (int k = begin; k < begin + count; k += Width) {
        // FP64 reciprocal square root. Subtract the coordinates before
        // forming the squared distance, including for near-edge targets.
        double inv = rsqrt(norm2(edge[k + lane], target));
        double one = wt[k + lane] * inv, three = one * (inv * inv);
#pragma unroll
        for (int j = 0; j < Width; j++) {
            double x = __shfl_sync(mask, one, j, Width);
            double y = __shfl_sync(mask, three, j, Width);
            double z = fifth ? __shfl_sync(mask, three * (inv * inv), j, Width) : 0;
#pragma unroll
            for (int i = 0; i < cols; i++) {
                double coeff = p[(lane + Width * i) * rows + k + j];
                a[i] = fma(coeff, x, a[i]);
                b[i] = fma(coeff, y, b[i]);
                if constexpr (fifth) c[i] = fma(coeff, z, c[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < cols; i++) {
        int j = lane + i * Width;
        double r2 = norm2(edge[j], target), r = sqrt(r2);
        w1[j] = a[i] * r;
        w3[j] = b[i] * (r * r2);
        if constexpr (fifth) w5[j] = c[i] * (r * r2 * r2);
    }
}

template <int N, int Width, bool fifth>
__global__ void uniform_weights(const int *__restrict__ offsets, const double3 *__restrict__ tx,
                                const double3 *__restrict__ sxbd, const double *__restrict__ wt,
                                const double *__restrict__ p, const int *__restrict__ levels,
                                double *__restrict__ w1, double *__restrict__ w3, double *__restrict__ w5) {
    constexpr int rows = 29 * N;
    const int tid = threadIdx.x;
    const size_t start = offsets[blockIdx.x], end = offsets[blockIdx.x + 1];
    if (start == end) return;
    const double3 *geom = sxbd + size_t(blockIdx.x) * 3 * rows;
    __shared__ int sizes[4];
    __shared__ unsigned short queue[4][3 * chunk];
    // With P0 = I, scaling back to the same base nodes cancels both
    // inverse powers. Check the actual table before using this shortcut.
    bool different = false;
    for (int i = tid; i < N * N; i += threads)
        different |= p[i / N * rows + i % N] != double(i / N == i % N);
    bool identity = !__syncthreads_or(different);
    for (size_t first = start; first < end; first += chunk) {
        const int pairs = min(int(end - first), chunk);
        if (tid < 4) sizes[tid] = 0;
        __syncthreads();
        // Each queue stores local (target, edge) IDs. Edges of the same
        // target can have different levels. Never touch the SSQ slots.
        for (int j = tid; j < 3 * pairs; j += threads) {
            int level = levels[3 * first + j];
            if (unsigned(level) < 4) queue[level][atomicAdd(&sizes[level], 1)] = j;
        }
        __syncthreads();
        // Start with the longest jobs. All groups use the same P and
        // weights at a given level, even when their edges differ.
        for (int level = 3; level >= 0; --level) {
            const int begin = level == 3 ? 13 * N : level == 2 ? 5 * N : level == 1 ? N : 0;
            const int count = level == 3 ? 16 * N : level == 2 ? 8 * N : level == 1 ? 4 * N : N;
            for (int job = tid / Width; job < sizes[level]; job += threads / Width) {
                const int item = queue[level][job], lane = tid % Width;
                const size_t index = (3 * first + item) * N;
                if (level == 0 && identity) {
#pragma unroll
                    for (int i = lane; i < N; i += Width) {
                        w1[index + i] = w3[index + i] = wt[i];
                        if constexpr (fifth) w5[index + i] = wt[i];
                    }
                } else {
                    project<N, Width, fifth>(lane, begin, count, geom + rows * (item % 3),
                                      tx[first + item / 3], wt, p, w1 + index, w3 + index, fifth ? w5 + index : nullptr);
                }
            }
        }
        // Finish reading the local queue before reusing it.
        __syncthreads();
    }
}
} // namespace

template<bool fifth>
static int uniform64(int patches, int order, const int *offsets, const double *tx,
                                          const double *sxbd, const double *wparam, const double *p,
                                          const int *levels, double *w1, double *w3, double *w5, void *stream) {
    if (patches < 0 || (order != 16 && order != 24)) return cudaErrorInvalidValue;
    if (!patches) return cudaSuccess;
    if (!offsets || !tx || !sxbd || !wparam || !p || !levels || !w1 || !w3 || (fifth && !w5))
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    auto targets = reinterpret_cast<const double3 *>(tx);
    auto edges = reinterpret_cast<const double3 *>(sxbd);
    if (order == 16)
        uniform_weights<16, 8, fifth>
            <<<patches, threads, 0, s>>>(offsets, targets, edges, wparam, p, levels, w1, w3, w5);
    else
        uniform_weights<24, 8, fifth>
            <<<patches, threads, 0, s>>>(offsets, targets, edges, wparam, p, levels, w1, w3, w5);
    return cudaGetLastError();
}

extern "C" int linepot16_cuda_uniform_r64(int patches, int order, const int *offsets, const double *tx,
                                          const double *sxbd, const double *wparam, const double *p,
                                          const int *levels, double *w1, double *w3, void *stream) {
    return uniform64<false>(patches,order,offsets,tx,sxbd,wparam,p,levels,w1,w3,nullptr,stream);
}

extern "C" int linepot16_cuda_uniform5_r64(int patches, int order, const int *offsets, const double *tx,
                                          const double *sxbd, const double *wparam, const double *p,
                                          const int *levels, double *w1, double *w3, double *w5, void *stream) {
    return uniform64<true>(patches,order,offsets,tx,sxbd,wparam,p,levels,w1,w3,w5,stream);
}
