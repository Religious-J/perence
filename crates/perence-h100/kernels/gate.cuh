#pragma once
#include "fp8.cuh"
#include "../../perence-a100/kernels/primitives.cuh"

namespace hopper {
__global__ __launch_bounds__(1024)
void gate_quant(const float *__restrict__ raw,const float *__restrict__ x,const BF *__restrict__ norm,
                int8_t *__restrict__ q,float *__restrict__ xs) {
    cudaTriggerProgrammaticLaunchCompletion();
    int row=blockIdx.x,t=threadIdx.x;
    float4 v=delta_values(raw,x,norm,row,4*t);
    float s=peak_scale(block_peak<1024>(peak4(v)));
    if(!t) xs[row]=s;
    reinterpret_cast<int*>(q)[row*1024+t]=pack4(v,__frcp_rn(s));
}

// decode_state signals only once QKV has been published. Compute the
// independent sigmoid while the recurrent update is in flight. The next
// projection may preload its immutable weights, but must wait for q and xs.
__global__ __launch_bounds__(1024)
void overlap_gate(const float *raw,const float *x,const BF *norm,int8_t *q,float *xs) {
    cudaTriggerProgrammaticLaunchCompletion();
    int row=blockIdx.x,t=threadIdx.x,offset=t*4;
    auto z=load4(x+row*12288+8192+offset),w=unpack4(norm+offset%128);
    z={logistic(z.x),logistic(z.y),logistic(z.z),logistic(z.w)};
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float4 f;
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3},[%4];"
        :"=f"(f.x),"=f"(f.y),"=f"(f.z),"=f"(f.w):"l"(raw+row*4096+offset):"memory");
    f=scaled(f,rsqrtf(warp_sum(dot4(f,f))/128.f+1e-6f));
    float4 v={f.x*w.x*z.x,f.y*w.y*z.y,f.z*w.z*z.z,f.w*w.w*z.w};
    float scale=peak_scale(block_peak<1024>(peak4(v)));
    if(!t) xs[row]=scale;
    reinterpret_cast<int*>(q)[row*1024+t]=pack4(v,__frcp_rn(scale));
}

inline cudaError_t linked_gate(cudaStream_t s,const float *raw,const float *x,const BF *norm,
                               int8_t *q,float *xs) {
    return dependent(s,1,1024,0,overlap_gate,raw,x,norm,q,xs);
}
}
