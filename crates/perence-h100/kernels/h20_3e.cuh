#pragma once
#include <cuda_runtime.h>
#include <cstring>

namespace hopper {
// Perence uses one CUDA device per process.
inline bool h20_3e() {
    static const bool selected=[] {
        int device=0;
        cudaDeviceProp p{};
        return cudaGetDevice(&device)==cudaSuccess
            && cudaGetDeviceProperties(&p,device)==cudaSuccess
            && p.major==9 && p.minor==0 && p.multiProcessorCount==78
            && std::strcmp(p.name,"NVIDIA H20-3e")==0;
    }();
    return selected;
}
}
