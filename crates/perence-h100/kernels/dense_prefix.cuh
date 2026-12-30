#pragma once
#include <cstdint>
#include <cstdlib>

namespace hopper {

// A fresh sequence cannot select a sparse subset until its 513th four-token
// group. The first 2048 tokens form an integral number of 16-token tiles.
constexpr bool dense_prefix(bool enabled,int batch,int len,int tail,int start,int mode,int stride) {
    return enabled && batch==1 && len>=2052 && !tail && !start && !(mode&8) && stride>512;
}

constexpr uint64_t prefix_graph_key(uint64_t id,bool initial) {
    // The engine key uses at most 62 bits (batch<=128, rows<=8192).
    return initial ? id|(uint64_t(1)<<63) : id;
}

// H20-3e: 78 SMs * 8 resident single-warp blocks / 2 KV heads per row.
// Keep the dense cut on a 16-query tile and the final sparse wave nearly full.
// Moving the cut earlier is exact: group_start uses physical row order when
// groups <= 512, so rows below 2048 never consult an unpopulated top entry.
constexpr int prefix_rows(int m) {
    constexpr int wave=78*8/2,goal=wave-16;
    int delta=(goal+wave-(m-2048)%wave)%wave;
    return 2048-delta/16*16;
}

#ifdef __CUDACC__
// Both paths use one warp per query and the same ordered 16-key MMA loop.
// The first kernel shares decoded K/V tiles among four consecutive queries.
// Never send a short suffix through split_grouped, which changes reductions.
inline void prefix_attention(cudaStream_t stream,const Row *rows,const int *pages,
                             const float *qkv,const float *query,History cache,const int *top,
                             float *out,int m) {
    const int prefix=prefix_rows(m);
    sparse80::grouped<false,4><<<prefix/4*2,128,0,stream>>>(
        rows,pages,qkv,query,cache,top,out,nullptr,prefix);
    sparse80::grouped<false><<<(m-prefix)*2,32,0,stream>>>(
        rows+prefix,pages,qkv+prefix*9216,query+prefix*4096,cache,
        top+prefix*512,out+prefix*4096,nullptr);
}
#endif

}
