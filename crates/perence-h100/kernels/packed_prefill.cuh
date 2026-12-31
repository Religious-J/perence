#pragma once
#include "../../perence-a100/kernels/delta.cuh"

namespace hopper {
// Only the verifier's speculative state update consumes FP32 QKV.
// Preserve the exact BF16 rounding of the official checkpoints.
__global__ void expand_verify(const BF *__restrict__ src,float *__restrict__ dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    reinterpret_cast<float4*>(dst)[i]=unpack4(src+i*4);
}

// The packed prompts are uniform and have no partial 16-row tile. Use one
// blockIdx.z plane per sequence, leaving verifier rows outside this grid.
template<int Layers>
inline void packed_gdn(cudaStream_t s,const Row *rows,int groups,int width,const BF *raw,
                       const float *side,const BF *decay,const BF *dt,const BF *conv,
                       float *history,float *state,float *values,float *rec,void *workspace) {
    a100_delta::factors<false,true><<<dim3(16,width/16,groups),256,0,s>>>(width,raw,side,decay,dt,
        static_cast<a100_delta::Tile*>(workspace),nullptr,rows,conv,history,values);
    a100_delta::recur<Layers>(s,rows,groups,width,values,state,rec,workspace);
}
}
