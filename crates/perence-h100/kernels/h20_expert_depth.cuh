#pragma once
#include <cuda_runtime.h>
#include <cstring>

namespace hopper::experts {
inline int gate_depth(const cudaDeviceProp &p,int m) {
    if(p.major!=9 || p.minor!=0 || p.multiProcessorCount!=78
       || std::strcmp(p.name,"NVIDIA H20-3e")!=0) return 3;
    if(m==1) return 5;
    if(m==2 || m==6 || m==8) return 4;
    return 3;
}

inline int gate_depth(int m) {
    // The server uses visible device zero. Resolve once, outside graph replay.
    static const auto prop=[] {
        cudaDeviceProp p{};
        if(cudaGetDeviceProperties(&p,0)!=cudaSuccess) return cudaDeviceProp{};
        return p;
    }();
    return gate_depth(prop,m);
}
}
