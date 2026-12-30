#pragma once
#include <cuda_runtime.h>
#include <cstring>

namespace hopper {
inline bool link_prefetch_allowed(const cudaDeviceProp &p,int m) {
    return m>=1 && m<=8 && p.major==9 && p.minor==0 && p.multiProcessorCount==78
           && std::strcmp(p.name,"NVIDIA H20-3e")==0;
}

inline bool prefetch_link_weights(int m) {
    // The server uses visible device zero. Resolve once, outside graph replay.
    static const auto prop=[] {
        cudaDeviceProp p{};
        if(cudaGetDeviceProperties(&p,0)!=cudaSuccess) return cudaDeviceProp{};
        return p;
    }();
    return link_prefetch_allowed(prop,m);
}
}
