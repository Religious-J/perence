#pragma once

// Included inside hopper::experts. Extend only the projection grids.
// route_plan and quant_mid128 still see exactly 8*m routes. Reduction
// adds the independent shared result from the final m rows as before.
inline dim3 decode_grid(Workspace ws,int groups,int columns,bool gate) {
    if(ws.extra.mid && (gate || ws.extra.gu)) {
        // Warp decode has 64 column tiles and at most 16 routes. Put
        // shared CTAs first to keep the longer BF16 Gate off the tail.
        // For larger batches interleave with grouped FP8 tiles along y.
        int tiles=(ws.m+15)/16;
        int blocks=tiles*(gate && ws.extra.gu?width:hidden)/8;
        if(warp_rows(ws.m)) return dim3(groups,columns+blocks/groups);
        groups+=blocks/columns;
    }
    return dim3(groups,columns);
}

// FP8 CTAs contain 4 warps. Compute the 16 partial dot products used
// by the 512-thread BF16 projection in four passes, retaining its exact
// K partition and summation order. Reuse the FP8 dynamic shared memory.
template<bool Double>
__device__ __forceinline__ void shared_up(Workspace ws,int tile) {
    extern __shared__ __align__(1024) int8_t buf[];
    // Both Gate implementations reserve at least 4*(64+8)*128 bytes.
    auto *parts=reinterpret_cast<float4*>(buf);
    int lane=threadIdx.x%32,warp=threadIdx.x/32,group=lane/4;
    int row=tile/(width/8)*16+group,col=tile%(width/8)*8;
    #pragma unroll 1
    for(int i=warp;i<16;i+=4) {
        int k=i*32+(lane%4)*8;
        auto *a=ws.extra.x+min(row,ws.m-1)*hidden+k;
        auto *b=ws.extra.x+min(row+8,ws.m-1)*hidden+k;
        auto *w=ws.extra.gu+(col+group)*hidden+k;
        parts[i*32+lane]=hc80::dot<hidden,16,Double>(a,w,b);
        parts[(16+i)*32+lane]=hc80::dot<hidden,16,Double>(a,w+width*hidden,b);
    }
    __syncthreads();
    // Warp 0 reduces G, warp 1 reduces U. Only the final product
    // is stored to global memory, with the original BF16 rounding.
    if(warp<2) {
        auto *p=parts+warp*16*32+lane;
        float4 d=p[0];
        #pragma unroll
        for(int i=1;i<16;i++) {
            float4 f=p[i*32];
            d.x+=f.x; d.y+=f.y;
            if constexpr(Double) { d.z+=f.z; d.w+=f.w; }
        }
        p[0]=d;
    }
    __syncthreads();
    if(warp || row>=ws.m) return;
    auto product=[](float g,float u) { return BF(swish(float(BF(g)))*float(BF(u))); };
    float4 g=parts[lane],u=parts[16*32+lane];
    BF *y=ws.extra.mid+row*width+col+2*(lane%4);
    y[0]=product(g.x,u.x);
    y[1]=product(g.y,u.y);
    if constexpr(Double) if(row+8<ws.m) {
        y[8*width]=product(g.z,u.z);
        y[8*width+1]=product(g.w,u.w);
    }
}

template<bool Double>
__device__ __forceinline__ void shared_down_tile(Workspace ws,int tile) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32,group=lane/4;
    int row=tile/(hidden/8)*16+group,col=tile%(hidden/8)*8;
    int k=warp*32+(lane%4)*8;
    auto *a=ws.extra.mid+min(row,ws.m-1)*width+k;
    auto *b=ws.extra.mid+min(row+8,ws.m-1)*width+k;
    auto *w=ws.extra.down+(col+group)*width+k;
    auto d=hc80::reduce<4,Double>(hc80::dot<width,4,Double>(a,w,b),lane,warp);
    if(warp || row>=ws.m) return;
    auto *y=ws.terms+(ws.m*routes+row)*hidden+col+2*(lane%4);
    *reinterpret_cast<float2*>(y)={d.x,d.y};
    if constexpr(Double) if(row+8<ws.m) *reinterpret_cast<float2*>(y+8*hidden)={d.z,d.w};
}

template<bool Gate>
__device__ __forceinline__ void shared_tile(Workspace ws,int tile) {
    if constexpr(Gate) {
        if(ws.extra.gu) return ws.m<=8?shared_up<false>(ws,tile):shared_up<true>(ws,tile);
    } else {
        // As for routed Down, wait for quant_mid128, which waits for Gate.
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    return ws.m<=8?shared_down_tile<false>(ws,tile):shared_down_tile<true>(ws,tile);
}
