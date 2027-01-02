#pragma once
#include "links.cuh"

namespace hopper {
// Identical [2,rows,2048] FP32 partials to the K=2048 cuBLAS batches.
// A warp group owns 64 output channels of one half. Each stage holds
// four K=64 weight panels and four activation panels padded to eight rows.
constexpr int out_stages=5;
constexpr int out_panel=4*(64+8)*128;

__global__ __launch_bounds__(128)
void verify_out4(const __grid_constant__ CUtensorMap x,const __grid_constant__ CUtensorMap w,
                 float *y,int rows) {
    constexpr int lead=out_stages-1;
    extern __shared__ __align__(1024) int8_t buf[];
    __shared__ uint64_t ready[out_stages];
    unsigned base=unsigned(__cvta_generic_to_shared(buf));
    unsigned bar=unsigned(__cvta_generic_to_shared(ready));
    int t=threadIdx.x,warp=t/32,lane=t%32;
    int half=blockIdx.x/32,col=(blockIdx.x%32)*64;
    auto stage=[&](int i,bool weights,bool input) {
        unsigned b=bar+(i%out_stages)*8,at=base+(i%out_stages)*out_panel;
        int k=half*4096+i*512;
        if(weights) {
            // The transaction completes only when both tensors have arrived.
            expect(b,out_panel);
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0], [%1,{%2,%3,0}], [%4];"
                         ::"r"(at),"l"(&w),"r"(k),"r"(col),"r"(b):"memory");
        }
        if(input)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0], [%1,{%2,0,0}], [%3];"
                         ::"r"(at+4*8192),"l"(&x),"r"(k),"r"(b):"memory");
    };
    if(!t) {
        #pragma unroll
        for(int i=0;i<out_stages;i++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar+i*8):"memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        #pragma unroll
        for(int i=0;i<lead;i++) stage(i,true,false);
    }
    // The GDN pack also reads y as scratch. Only w is independent.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if(!t) {
        #pragma unroll
        for(int i=0;i<lead;i++) stage(i,false,true);
    }
    __syncthreads();
    float d[4]={};
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for(int i=0;i<8;i++) {
        if(i==6) cudaTriggerProgrammaticLaunchCompletion();
        if(!t && i+lead<8) stage(i+lead,true,true);
        await_tile(bar+(i%out_stages)*8,(i/out_stages)%2);
        unsigned at=base+(i%out_stages)*out_panel;
        // One ordered K chain per result, down to the last 16-element fragment.
        #pragma unroll
        for(int j=0;j<4;j++) {
            #pragma unroll
            for(int k=0;k<4;k++)
                bfmma(d,descriptor(at+8192*j+k*32),descriptor(at+4*8192+1024*j+k*32));
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        // Every warp has finished reading the slot before the next refill.
        __syncthreads();
    }
    int row=lane%4*2;
    if(row<rows) {
        auto dst=y+(half*rows+row)*2048+col+16*warp+lane/4;
        dst[0]=d[0];dst[8]=d[2];
        if(row+1<rows) { dst[2048]=d[1];dst[2048+8]=d[3]; }
    }
}

inline cudaError_t project_out4(cudaStream_t s,const BF *x,const BF *w,float *y,int rows=4) {
    if(rows<1 || rows>4) return cudaErrorInvalidValue;
    constexpr int bytes=out_stages*out_panel;
    static const auto init=cudaFuncSetAttribute(verify_out4,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(init!=cudaSuccess) return init;
    // Express K in bytes. Advancing the final coordinate by one moves
    // 64 BF16 columns within the same row. No weight repacking is needed.
    auto encode=[](CUtensorMap &map,const BF *p,int rows,int tile) {
        cuuint64_t dim[3]={8192,cuuint64_t(rows),4},stride[2]={8192,128};
        cuuint32_t box[3]={128,cuuint32_t(tile),4},step[3]={1,1,1};
        return cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,3,const_cast<BF*>(p),
                dim,stride,box,step,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    };
    CUtensorMap a,b;
    if(encode(a,x,rows,8)!=CUDA_SUCCESS || encode(b,w,2048,64)!=CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    return dependent(s,64,128,bytes,verify_out4,a,b,y,rows);
}
}
