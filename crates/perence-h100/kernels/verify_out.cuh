#pragma once
#include "links.cuh"

namespace hopper {
// Same [2,4,2048] FP32 partials as the two K=2048 cuBLAS batches.
// One warp group covers 64 output channels of one half. Keep a single
// ordered K chain per result, including the final 16-element fragment.
__global__ __launch_bounds__(128)
void verify_out4(const BF *x,const BF *w,float *y) {
    constexpr int panel=72*128; // 64 weight rows + 4 activations padded to 8
    constexpr int stages=8,lookahead=stages-1;
    int half=blockIdx.x/32,col=(blockIdx.x%32)*64;
    int t=threadIdx.x,warp=t/32,lane=t%32,r=t/8,seg=t%8;
    const BF *a=w+col*4096+half*2048+seg*8;
    const BF *b=x+min(r,3)*4096+half*2048+seg*8;
    extern __shared__ __align__(1024) int8_t buf[];
    unsigned base=static_cast<unsigned>(__cvta_generic_to_shared(buf));

    auto stage=[&](int i,bool weights,bool input) {
        unsigned at=base+(i%(stages*2))*panel;
        if(weights) {
            unsigned long long hint;
            asm("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(hint));
            #pragma unroll
            for(int j=0;j<4;j++) {
                int row=r+j*16;
                auto ptr=a+row*4096+i*64;
                auto target=at+swizzle(row,seg);
                asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2;"
                             ::"r"(target),"l"(ptr),"l"(hint):"memory");
            }
        }
        if(input && t<64)
            copy16(at+8192+swizzle(r,seg),reinterpret_cast<const int8_t*>(b+64*i),r<4);
    };
    // Preload just the first 128 K elements. The preceding GDN pack
    // consumes y as scratch, so both x reads and y writes depend on it.
    stage(0,true,false);
    stage(1,true,false);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    #pragma unroll
    for(int i=0;i<lookahead;i++) {
        stage(2*i,i!=0,true);
        stage(2*i+1,i!=0,true);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    float d[4]={};
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll 4
    for(int i=0;i<16;i++) {
        // During the last four panels HC can fetch the independent
        // residual and gate. It waits for both halves before reading y.
        if(i==12) cudaTriggerProgrammaticLaunchCompletion();
        asm volatile("cp.async.wait_group %0;"::"n"(lookahead-1):"memory");
        __syncthreads();
        if(i+lookahead<16) {
            stage(2*(i+lookahead),true,true);
            stage(2*(i+lookahead)+1,true,true);
        }
        // Empty commits drain the last groups using the same wait depth.
        asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for(int p=0;p<2;p++) {
            unsigned at=base+((i%stages)*2+p)*panel;
            #pragma unroll
            for(int k=0;k<4;k++)
                bfmma(d,descriptor(at+k*32),descriptor(at+8192+k*32));
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    int row=lane%4*2;
    if(row<4) {
        auto dst=y+(half*4+row)*2048+col+16*warp+lane/4;
        dst[0]=d[0];dst[2048]=d[1];dst[8]=d[2];dst[2048+8]=d[3];
    }
}

inline cudaError_t project_out4(cudaStream_t s,const BF *x,const BF *w,float *y) {
    constexpr int bytes=16*72*128;
    static const auto init=cudaFuncSetAttribute(verify_out4,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(init!=cudaSuccess) return init;
    return dependent(s,64,128,bytes,verify_out4,x,w,y);
}
}
