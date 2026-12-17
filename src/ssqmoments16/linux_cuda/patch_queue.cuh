#pragma once
#include <cuda_runtime.h>

namespace ssq16 {
// One queue per block. A warp reserves space for all its hits in one
// operation. Index entries are relative to base, so the queue can be
// refilled for large patches. Each edge-target slot enters at most once.
template<int threads,int scans> struct PatchQueue {
    static_assert(threads%32==0);
    static constexpr int capacity=threads*scans;
    int index[capacity], total;

    __device__ int collect(size_t base,size_t end,const int *level,int *info) {
        if (threadIdx.x==0) total=0;
        __syncthreads();
        int lane=threadIdx.x%32;
        for (int t=0;t<scans;++t) {
            int offset=t*threads+threadIdx.x;
            size_t i=base+offset;
            bool active=i<end && level[i]==4;
            if (i<end) info[i]=0;
            unsigned mask=__ballot_sync(0xffffffff,active);
            if (mask) {
                int pos=lane==0 ? atomicAdd(&total,__popc(mask)):0;
                pos=__shfl_sync(0xffffffff,pos,0);
                if (active) index[pos+__popc(mask & ((1u<<lane)-1))]=offset;
            }
        }
        __syncthreads();
        return total;
    }
};
} // namespace ssq16
