#pragma once
#include "links.cuh"

namespace hopper {
// One warp group owns 64 output columns for both halves of a 17..32 row
// batch. Preserve hc80::project<2048,8,true>'s eight FP32 accumulators and
// the order of the two K=16 products in each 32-element strip.
template<bool Round>
__global__ __launch_bounds__(128)
void batch_linear(const __nv_bfloat16 *__restrict__ x,const __nv_bfloat16 *__restrict__ w,
                  float *__restrict__ y,int m,int n) {
    constexpr int Stages=3,Stride=(64+32)*128;
    __shared__ __align__(1024) int8_t tiles[Stages][Stride];
    unsigned base=unsigned(__cvta_generic_to_shared(tiles));
    int t=threadIdx.x,col=blockIdx.x*64;
    auto load=[&](int p) {
        int row=t/16,seg=t%16;
        // Each lane of the old MMA loaded eight BF16 values. Its low four
        // participated in the first product and its high four in the next.
        int k=p*64+(seg/8)*32+(seg%4)*8+((seg%8)/4)*4;
        unsigned at=base+(p%Stages)*Stride;
        #pragma unroll
        for(int i=0;i<64;i+=8) {
            int r=i+row;
            unsigned addr=at+swizzle(r,seg/2)+(seg%2)*8;
            asm volatile("cp.async.ca.shared.global [%0],[%1],8;" ::
                         "r"(addr),"l"(w+(col+r)*2048+k):"memory");
            if(i<32)
                asm volatile("cp.async.ca.shared.global [%0],[%1],8,%2;" ::
                             "r"(addr+8192),"l"(x+(r<m?r:0)*2048+k),"r"(r<m?8:0):"memory");
        }
    };
    #pragma unroll
    for(int i=0;i<Stages-1;i++) {
        load(i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    float sums[8][16]={};
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll 1
    for(int group=0;group<32;group+=4) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            int p=group+j;
            if(p+Stages-1<32) load(p+Stages-1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group %0;" :: "n"(Stages-1):"memory");
            __syncthreads();
            unsigned at=base+(p%Stages)*Stride;
            #pragma unroll
            for(int i=0;i<4;i++)
                bfmma(sums[j*2+i/2],descriptor(at+32*i),descriptor(at+8192+32*i));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            __syncthreads();
        }
    }
    int lane=t%32;
    #pragma unroll
    for(int j=0;j<16;j++) {
        float sum=sums[0][j];
        #pragma unroll
        for(int i=1;i<8;i++) sum+=sums[i][j];
        int r=lane%4*2+j%2+j/4*8;
        int c=t/32*16+lane/4+j/2%2*8;
        if(r<m) y[r*n+col+c]=Round?float(__float2bfloat16_rn(sum)):sum;
    }
}

template<bool Round=true>
inline void batch_project(cudaStream_t s,const __nv_bfloat16 *x,const __nv_bfloat16 *w,float *y,int m,int n) {
    batch_linear<Round><<<n/64,128,0,s>>>(x,w,y,m,n);
}
}
