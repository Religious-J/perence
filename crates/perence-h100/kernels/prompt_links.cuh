#pragma once
#include "linear.cuh"

// One warpgroup mixes the four HC streams for 64 tokens. For a partial
// tile, reuse a valid row from the previous tile in the inactive lanes.
// Inactive outputs are discarded, so there is no extra padding in scratch.
namespace hopper {
__device__ __forceinline__ void load_hc_panel(unsigned base,const BF *low,const BF *up,int m,int k) {
    int row=threadIdx.x/8,seg=threadIdx.x%8;
    #pragma unroll
    for(int j=0;j<128;j+=16) {
        int r=row+j;
        if(j<64) {
            int token=blockIdx.y*64+r;
            if(token>=m) token-=64;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
                "r"(base+swizzle(r,seg)),"l"(low+token*256+k+8*seg):"memory");
        }
        // Each stream contributes 32 columns. Reorder the two adjacent
        // GMMA accumulator pairs so each lane can store one float4.
        int c=(r/32)*2048+blockIdx.x*32+(r&17)+((r&6)<<1)+((r&8)>>2);
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
            "r"(base+swizzle(64+r,seg)),"l"(up+c*256+k+8*seg):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}

constexpr int hc_panel_bytes=(64+128)*128;

template<bool PackedOnly>
__global__ __launch_bounds__(128)
void mix_prompt(const float *x,const BF *low,const BF *up,float *out,int m,
                const BF *weight,const float *stats,BF *packed) {
    extern __shared__ __align__(1024) unsigned char tile[];
    unsigned base=unsigned(__cvta_generic_to_shared(tile));
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    float d[2][32]={};
    #pragma unroll
    for(int i=0;i<2;i++) load_hc_panel(base+i*hc_panel_bytes,low,up,m,i*64);
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
    #pragma unroll
    for(int i=0;i<4;i++) {
        constexpr int A=8192;
        if(i<3) asm volatile("cp.async.wait_group 1;":::"memory");
        else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        unsigned at=base+(i%2)*hc_panel_bytes;
        #pragma unroll
        for(int j=0;j<4;j++) {
            auto a=descriptor(at+j*32);
            #pragma unroll
            for(int n=0;n<2;n++) bfmma(d[n],a,descriptor(at+(n+1)*A+j*32));
        }
        asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
        if(i<2) {
            asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
            __syncthreads();
            load_hc_panel(at,low,up,m,(i+2)*64);
        }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");

    #pragma unroll
    for(int side=0;side<2;side++) {
        int c=blockIdx.x*32+side*16+4*(lane%4);
        float4 scales[4];
        #pragma unroll
        for(int h=0;h<4;h++) scales[h]=unpack4(weight+h*2048+c);
        #pragma unroll
        for(int j=0;j<2;j++) {
            int r=blockIdx.y*64+warp*16+lane/4+j*8;
            if(r>=m)continue;
            auto inv=load4(stats+r*4);
            float4 result{};
            #pragma unroll
            for(int h=0;h<4;h++) {
                float s=h==0?inv.x:h==1?inv.y:h==2?inv.z:inv.w;
                auto a=load4(x+r*8192+h*2048+c),w=scales[h];
                auto *v=d[h/2]+16*(h%2)+8*side+2*j;
                result.x=fmaf(a.x*s*(1.f+w.x),hc80::sigmoid(v[0]),result.x);
                result.y=fmaf(a.y*s*(1.f+w.y),hc80::sigmoid(v[1]),result.y);
                result.z=fmaf(a.z*s*(1.f+w.z),hc80::sigmoid(v[4]),result.z);
                result.w=fmaf(a.w*s*(1.f+w.w),hc80::sigmoid(v[5]),result.w);
            }
            auto v=scaled(result,.25f);
            if constexpr(!PackedOnly)__stcs(reinterpret_cast<float4*>(out+r*2048+c),v);
            *reinterpret_cast<uint2*>(packed+r*2048+c)={hc80::pair(v.x,v.y),hc80::pair(v.z,v.w)};
        }
    }
}

template<bool PackedOnly=false>
inline cudaError_t prompt_links(cudaStream_t s,const float *x,BF *low,const BF *up,float *out,
                                int m,const BF *weight,const float *stats) {
    if(m<=1024 || m>8192)return cudaErrorInvalidValue;
    constexpr int Bytes=2*hc_panel_bytes;
    static const auto setup=cudaFuncSetAttribute(mix_prompt<PackedOnly>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,Bytes);
    if(setup!=cudaSuccess)return setup;
    mix_prompt<PackedOnly><<<dim3(64,(m+63)/64),128,Bytes,s>>>(
        x,low,up,out,m,weight,stats,low+256*m);
    return cudaGetLastError();
}
}
