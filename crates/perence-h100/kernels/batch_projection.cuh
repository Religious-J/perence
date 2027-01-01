#pragma once
#include "links.cuh"
#include "../../perence-a100/kernels/bf_dot.cuh"

namespace hopper {
// With 5..8 rows, put the weights on the 16-row side of the MMA. Each
// warp owns the same K stripe as hc80::project. Only the stores transpose.
template<bool Round>
__global__ __launch_bounds__(256,4)
void batch_eight(const __nv_bfloat16 *__restrict__ x,const __nv_bfloat16 *__restrict__ w,
                 float *__restrict__ y,int m,int n) {
    int t=threadIdx.x,lane=t%32,warp=t/32,group=lane/4;
    int col=blockIdx.x*16,k=warp*32+lane%4*8;
    auto *a=x+min(m-1,group)*2048+k;
    auto *b=w+(group+col)*2048+k;
    // The activation rows are shared across blocks. Stream weights past L1.
    auto load=[](const __nv_bfloat16 *p) {
        uint4 v;
        asm volatile("ld.global.L1::no_allocate.L2::128B.v4.b32 {%0,%1,%2,%3},[%4];"
                     :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
        return v;
    };
    float4 d{};
    #pragma unroll
    for(int p=0;p<8;p++) {
        auto l=load(b+p*256),h=load(b+p*256+8*2048),v=hc80::vec(a+p*256);
        hc80::mma(d,{l.x,h.x,l.y,h.y},v.x,v.y);
        hc80::mma(d,{l.z,h.z,l.w,h.w},v.z,v.w);
    }
    __shared__ float4 partial[8][32];
    partial[warp][lane]=d;
    __syncthreads();
    if(warp) return;
    #pragma unroll
    for(int i=1;i<8;i++) {
        auto v=partial[i][lane];
        d.x+=v.x; d.y+=v.y; d.z+=v.z; d.w+=v.w;
    }
    auto store=[&](int row,float lo,float hi) {
        if(row>=m)return;
        auto *dst=y+row*n+col+group;
        dst[0]=Round?float(__float2bfloat16_rn(lo)):lo;
        dst[8]=Round?float(__float2bfloat16_rn(hi)):hi;
    };
    store(lane%4*2,d.x,d.z);
    store(lane%4*2+1,d.y,d.w);
}

__device__ __forceinline__ void bfmma(float (&d)[8],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, %8,%9,1,1,1,0,0;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),
          "+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
        : "l"(a),"l"(b) : "memory");
}

// One warp group owns 64 output columns across 9..16 or 17..32 rows.
// Preserve hc80::project<2048,8,true>'s eight FP32 accumulators and
// the order of the two K=16 products in each 32-element strip.
template<bool Round,int Rows>
__global__ __launch_bounds__(128)
void batch_linear(const __nv_bfloat16 *__restrict__ x,const __nv_bfloat16 *__restrict__ w,
                  float *__restrict__ y,int m,int n) {
    constexpr int Stages=3,Stride=(64+Rows)*128;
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
            if(i<Rows)
                asm volatile("cp.async.ca.shared.global [%0],[%1],8,%2;" ::
                             "r"(addr+8192),"l"(x+(r<m?r:0)*2048+k),"r"(r<m?8:0):"memory");
        }
    };
    #pragma unroll
    for(int i=0;i<Stages-1;i++) {
        load(i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    float sums[8][Rows/2]={};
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
    for(int j=0;j<Rows/2;j++) {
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
    if(m<=8) batch_eight<Round><<<n/16,256,0,s>>>(x,w,y,m,n);
    else if(m<=16) batch_linear<Round,16><<<n/64,128,0,s>>>(x,w,y,m,n);
    else batch_linear<Round,32><<<n/64,128,0,s>>>(x,w,y,m,n);
}
}
