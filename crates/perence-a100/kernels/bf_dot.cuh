#pragma once
#include "primitives.cuh"

namespace hc80 {
__device__ __forceinline__ unsigned pair(float x,float y) {
    auto p=__floats2bfloat162_rn(x,y);
    return *reinterpret_cast<unsigned*>(&p);
}

__device__ __forceinline__ uint4 vec(const BF *p) {
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ uint4 vec(const float *p) {
    auto a=load4(p),b=load4(p+4);
    return {pair(a.x,a.y),pair(a.z,a.w),pair(b.x,b.y),pair(b.z,b.w)};
}

__device__ __forceinline__ void mma(float4 &d,uint4 a,unsigned x,unsigned y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}

template<int K,int W,bool Double=false,class T>
__device__ __forceinline__ float4 dot(const T *x,const BF *w,const T *extra=nullptr) {
    float4 d{};
    #pragma unroll
    for(int i=0;i<K/W/32;i++) {
        int q=32*i*W;
        auto a=vec(x+q),b=vec(w+q);
        uint4 c{};
        if constexpr(Double) c=vec(extra+q);
        mma(d,{a.x,c.x,a.y,c.y},b.x,b.y);
        mma(d,{a.z,c.z,a.w,c.w},b.z,b.w);
    }
    return d;
}

template<int W,bool Double=false>
__device__ __forceinline__ float4 reduce(float4 d,int lane,int warp) {
    __shared__ float2 lo[W][32];
    lo[warp][lane]={d.x,d.y};
    if constexpr(Double) {
        __shared__ float2 hi[W][32];
        hi[warp][lane]={d.z,d.w};
        __syncthreads();
        if(!warp) {
            #pragma unroll
            for(int i=1;i<W;i++) {
                d.z+=hi[i][lane].x;
                d.w+=hi[i][lane].y;
            }
        }
    } else __syncthreads();
    if(!warp) {
        #pragma unroll
        for(int i=1;i<W;i++){
            d.x+=lo[i][lane].x;
            d.y+=lo[i][lane].y;
        }
    }
    return d;
}

}
