#pragma once
#include "../../perence-a100/kernels/delta.cuh"
#include "../../perence-a100/kernels/attention.cuh"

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

// Keep the verifier and prefill on their original reduction trees. Only
// small verifier batches need FP32 QKV for the four-way split kernel.
template<class Cache>
inline void packed_qsa(cudaStream_t s,const Row *rows,const int *pages,const BF *raw,
                       const float *query,Cache cache,const int *top,BF *dest,int n,int tail,
                       int width,int bytes,float *expanded,float *scratch) {
    if(n>96)
        sparse80::grouped<true,4><<<2*n,128,bytes,s>>>(rows,pages,raw,query,cache,top,dest,nullptr);
    else if(n) {
        expand_verify<<<9*n,256,0,s>>>(raw,expanded);
        sparse80::split_grouped(s,rows,pages,expanded,query,cache,top,dest,n,scratch,4);
    }
    rows+=n;
    raw+=n*9216;
    query+=n*4096;
    top+=n*512;
    dest+=n*4096;
    if(tail<=1024)
        sparse80::grouped<true,4><<<2*tail,128,bytes,s>>>(rows,pages,raw,query,cache,top,dest,nullptr);
    else
        sparse80::grouped<false,4><<<dim3((width/4)*2,tail/width),128,0,s>>>(
            rows,pages,raw,query,cache,top,dest,nullptr,width);
}
}
