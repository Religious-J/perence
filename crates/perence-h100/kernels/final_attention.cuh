#pragma once
#include <cstdlib>
#include <initializer_list>

namespace hopper {

// Only entered for a single unverified prompt where first_expert_row has
// established that no earlier query output can affect the final readout.
constexpr int final_queries(int m,int stride,int first) {
    if(!first) return m;
    if(first==m) return 0;
    if(stride<=512) {
        if(m>1024) return (m-1)%4+1;
        return m>96?1:m;
    }
    // Smaller sparse chunks use a split depending on the ORIGINAL row count.
    return m>240?1:m;
}

#ifdef __CUDACC__
inline cudaError_t final_attention(cudaStream_t stream,const Row *rows,const int *pages,
                                    const float *qkv,const float *query,History cache,const int *top,
                                    float *out,int m,int stride,int keep,float *scratch) {
    int start=m-keep;
    // Keep the full output projection shape and initialize every discarded row.
    auto rc=cudaMemsetAsync(out,0,size_t(start)*4096*sizeof(float),stream);
    if(rc!=cudaSuccess) return rc;
    rows+=start;
    qkv+=start*9216;
    query+=start*4096;
    top+=start*512;
    out+=start*4096;
    if(stride>512) {
        // The original sparse kernel uses one unsplit warp for every query.
        dim3 grid=stride>8192?dim3(1,1,2):dim3(2);
        sparse80::grouped<false><<<grid,32,0,stream>>>(rows,pages,qkv,query,cache,top,out,nullptr);
    } else if(m>1024) {
        // Match the warp and tile boundaries of the original last four-row CTA.
        sparse80::grouped<false,4><<<2,128,0,stream>>>(rows,pages,qkv,query,cache,top,out,nullptr,keep);
    } else {
        // Match short_attention's four-way reduction even for one retained row.
        constexpr int bytes=4*16384+4*2048;
        static const auto setup=cudaFuncSetAttribute(sparse80::grouped<true,4,History>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(setup==cudaSuccess)
            sparse80::grouped<true,4><<<2,128,bytes,stream>>>(rows,pages,qkv,query,cache,top,out,nullptr);
        else
            sparse80::split_grouped(stream,rows,pages,qkv,query,cache,top,out,1,scratch,4);
    }
    return cudaGetLastError();
}
#endif

}
