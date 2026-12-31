#pragma once

// Included in hopper::experts by experts.cuh. Inspired by Tencent/hpc-ops#102.
// Output-oriented SM90 decode. Each warp streams 8 Gate/Up pairs (16
// channels for Down) of a single route. Four warps issue native FP8
// together, then consume the diagonal of the 64x8 output tile.
constexpr int warp_stage=(64+8)*128;
static_assert(hidden==2048 && width==512 && routes==8);

template<bool Gate,bool Local=false,bool PerRow=false>
__device__ __forceinline__ void warp_dot(const int8_t *x,const float *xs,const int *ids,
                                       Panel routed,Panel shared,Workspace ws,int column,float *mid=nullptr) {
    // Gate has four K stripes per output pair. Down uses two stripes
    // per output pair and handles two disjoint sets of 16 channels.
    constexpr int Parts=Gate?4:2;
    constexpr int K=Gate?hidden:width, N=Gate?2*width:hidden;
    constexpr int Blocks=K/128, Steps=Blocks/Parts, Jump=Gate?width:8;
    constexpr int Size=warp_stage, Stripes=4/Parts;
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    // Adjacent CTAs share a pair of columns of one expert in the one-row grid.
    const int rank=Local?(column%2)*4+blockIdx.x/2:blockIdx.x;
    if constexpr(Local) column=column/2*2+blockIdx.x%2;
    const int part=warp%Parts,stripe=warp/Parts;
    const bool common=!Local && rank>=ws.m*routes;
    const int token=common?rank-ws.m*routes:rank/routes;
    const int id=common?0:ids[rank];
    const int row=(column*Stripes+stripe)*(Gate?8:16);
    const int offset=id*N+row;
    const Panel panel=common?shared:routed;
    const int8_t *mat=(Gate?panel.gu:panel.down)+offset*K;
    const float *scales=(Gate?panel.gs:panel.ds)+(offset/128)*Blocks;
    const int8_t *vec=Gate?(((PerRow || common)?x:routed_input(ws))+token*K):ws.hq+rank*K;
    const float *act=Gate?((PerRow || common)?xs+token:routed_scales(ws)+token*Blocks)
                         :ws.hs+rank*(PerRow?1:Blocks);
    extern __shared__ __align__(1024) int8_t buf[];
    unsigned base=unsigned(__cvta_generic_to_shared(buf));
    // Rotate the loads across CTAs, but save partials by logical K.
    auto block=[&](int i,int p) {return (i*Parts+p+int(column))&(Blocks-1);};
    #pragma unroll
    for(int i=0;i<Steps;i++) {
        unsigned at=base+i*Size;
        int seg=lane%8;
        #pragma unroll
        for(int q=0;q<4;q++) {
            // In single-row Gate all warps fetch the same K stripe at a
            // time. Keep the original WGMMA layout and accumulation order.
            int r=Local?threadIdx.x/8:lane/8+4*q;
            int p=Local?q:part;
            auto ptr=mat+((r&7)+(r/8)*Jump)*K+block(i,p)*128+seg*16;
            stream_weight(at+swizzle(16*(Local?q:warp)+r,seg),ptr);
        }
        // Only the weight loads are independent of quant_mid128.
        if constexpr(!Gate) {
            if(!i) asm volatile("griddepcontrol.wait;" ::: "memory");
        }
        if(warp==0) {
            // Only four input columns are live. Zero the unused half of
            // the tile locally instead of issuing redundant global reads.
            *reinterpret_cast<uint4*>(buf+i*Size+8192+512+lane*16)={};
            int b=(lane/8)%Parts;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
                "r"(at+8192+swizzle(b,seg)),"l"(vec+block(i,b)*128+seg*16):"memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    int j=lane%Blocks;
    float scale=(PerRow || common)?1.f:scales[j+((Gate && lane>=16)?64:0)]*act[j];
    const float *ss=PerRow?(Gate?panel.gs:panel.ds)+id*N:(Gate?shared.gs:shared.ds);
    float sg=(PerRow || common)?ss[row+lane%8]:1.f;
    float su=(PerRow || common)?ss[row+lane%8+Jump]:1.f;
    float sx=(PerRow || common)?act[0]:1.f;
    __shared__ float2 sums[Stripes][Blocks][8];

    float d[Steps][4]={};
    #pragma unroll
    for(int i=0;i<Steps;i++) {
        unsigned at=base+i*Size;
        if(Steps-i==4) asm volatile("cp.async.wait_group 3;" ::: "memory");
        if(Steps-i==3) asm volatile("cp.async.wait_group 2;" ::: "memory");
        if(Steps-i==2) asm volatile("cp.async.wait_group 1;" ::: "memory");
        if(Steps-i==1) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for(int k=0;k<4;k++) multiply64(d[i],descriptor(at+k*32),descriptor(at+8192+k*32));
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    // MMA column part selects the input K slice that matches this
    // warp's weight rows. Keep both output rows of each lane group.
    #pragma unroll
    for(int i=0;i<Steps;i++) {
        if(lane%4==part/2)
            sums[stripe][block(i,part)][lane/4]={part%2?d[i][1]:d[i][0],part%2?d[i][3]:d[i][2]};
    }
    __syncthreads();
    if(part) return;
    float g=0,u=0;
    #pragma unroll
    for(int k=0;k<Blocks;k++) {
        float2 v=sums[stripe][k][lane%8];
        if constexpr(PerRow) {
            // The native format has one weight scale per output. Keep the
            // original ordered FP32 panel sum before either multiplication.
            g+=v.x;
            u+=v.y;
        } else {
            g=fmaf(v.x,__shfl_sync(0xffffffff,scale,k),g);
            u=fmaf(v.y,__shfl_sync(0xffffffff,scale,(Gate?16:0)+k),u);
        }
    }
    if(lane>=8) return;
    g=(g*sg)*sx; u=(u*su)*sx;
    if constexpr(Gate) (Local?mid:ws.terms)[rank*width+row+lane]=gated_product(g,u,Local || ws.bf16_shared);
    else {
        ws.terms[rank*hidden+row+lane]=ws.bf16_shared?rounded(g):g;
        ws.terms[rank*hidden+row+lane+Jump]=ws.bf16_shared?rounded(u):u;
    }
}

template<bool Gate>
__global__ void row_warp(const int8_t *x,const float *xs,const int *ids,Panel r,Panel s,Workspace ws) {
    if constexpr(Gate) cudaTriggerProgrammaticLaunchCompletion();
    warp_dot<Gate,false,true>(x,xs,ids,r,s,ws,blockIdx.y);
}

inline cudaError_t launch_row_warp(cudaStream_t stream,const int8_t *x,const float *xs,const int *ids,
                                   Panel r,Panel s,Workspace ws) {
    int count=ws.m*total;
    row_warp<true><<<dim3(count,width/8),128,4*warp_stage,stream>>>(x,xs,ids,r,s,ws);
    auto status=dependent(stream,count,128,0,quant_vec<1,true>,reinterpret_cast<float4*>(ws.terms),
                          reinterpret_cast<int*>(ws.hq),ws.hs);
    if(status!=cudaSuccess)return status;
    return dependent(stream,dim3(count,hidden/32),128,2*warp_stage,row_warp<false>,x,xs,ids,r,s,ws);
}

template<bool Gate,bool Extra>
__device__ __forceinline__ void warp_tile(const int8_t *x,const float *xs,const int *ids,Panel r,Panel s,Workspace ws) {
    if constexpr(Gate) cudaTriggerProgrammaticLaunchCompletion();
    static_assert(width/8==64 && hidden/32==64);
    int column=blockIdx.y;
    if constexpr(Extra) {
        int extra=gridDim.y-64;
        if(column<extra) return shared_tile<Gate>(ws,column*gridDim.x+blockIdx.x);
        column-=extra;
    }
    warp_dot<Gate>(x,xs,ids,r,s,ws,column);
}

template<bool Extra>
__global__ void warp_decode_gate(const int8_t *x,const float *xs,const int *ids,Panel r,Panel s,Workspace ws) {
    warp_tile<true,Extra>(x,xs,ids,r,s,ws);
}

template<bool Extra>
__global__ void warp_decode_down(const int *ids,Panel r,Panel s,Workspace ws) {
    warp_tile<false,Extra>(nullptr,nullptr,ids,r,s,ws);
}

// Split only the 256 independent BF16 Down tiles. The two grids cover
// [0, first_shared) and [first_shared, 32) groups of 8. Every routed
// tile still has exactly one writer. Schedule the second group inside
// Down while routed CTAs wait for their Gate/Up activation.
constexpr int first_shared=8;
constexpr int insert_shared=16;
constexpr int next_shared=32-first_shared;

__global__ void warp_decode_gate_local(const int *ids,Panel r,Workspace w,float *mid) {
    cudaTriggerProgrammaticLaunchCompletion();
    if(blockIdx.y<first_shared) return shared_tile<true>(w,blockIdx.y*8+blockIdx.x);
    warp_dot<true,true>(nullptr,nullptr,ids,r,{},w,blockIdx.y-first_shared,mid);
}

// Each Down CTA quantizes 4 groups of 128 from the rounded Gate output.
// This overlaps the activation work with the weight loads and eliminates
// the separate quantization grid. A separate source is essential here:
// other CTAs can already be overwriting ws.terms with their Down outputs.
__global__ void warp_decode_down_local(const int *ids,Panel r,Workspace w,const float *mid) {
    constexpr int Parts=2, Steps=2, Stripes=2;
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int rank=blockIdx.x, tile=blockIdx.y, part=warp%Parts, stripe=warp/Parts;
    if(tile>=insert_shared && tile<insert_shared+next_shared) {
        shared_down_tile<false>(w,(tile-insert_shared+first_shared)*8+rank);
        cudaGridDependencySynchronize();
        return;
    }
    if(tile>=insert_shared+next_shared) tile-=next_shared;
    int y=tile%2;
    tile=tile/2*2+rank%2;
    rank=y*4+rank/2;
    int row=(tile*Stripes+stripe)*16;
    int off=ids[rank]*hidden+row;
    auto *mat=r.down+off*512;
    auto *scales=r.ds+(off/128)*4;
    extern __shared__ __align__(1024) int8_t buf[];
    unsigned base=unsigned(__cvta_generic_to_shared(buf));
    auto block=[&](int i,int p){return (i*Parts+p+tile)&3;};
    #pragma unroll
    for(int i=0;i<Steps;i++){
        int seg=lane%8;
        #pragma unroll
        for(int q=0;q<4;q++){
            int j=lane/8+4*q;
            unsigned dst=base+i*warp_stage+swizzle(16*warp+j,seg);
            auto *ptr=mat+j*512+block(i,part)*128+seg*16;
            stream_weight(dst,ptr);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    int b=block(stripe,part);
    // These four K-block scales are immutable model weights.
    float4 ds;
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3},[%4];"
                 :"=f"(ds.x),"=f"(ds.y),"=f"(ds.z),"=f"(ds.w):"l"(scales):"memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float4 v=reinterpret_cast<const float4*>(mid)[rank*128+b*32+lane];
    float peak=__uint_as_float(__reduce_max_sync(0xffffffff,__float_as_uint(peak4(v))));
    peak=fmaxf(peak,1e-10f);
    float scale=peak*(1.f/448.f);
    int q=pack4(v,__fdividef(448.f,peak));
    __shared__ float factors[4];
    if(!lane) factors[b]=scale;
    // Each warp quantizes one K stripe. Both sets of output rows
    // consume the same two activation columns in a WGMMA stage.
    *reinterpret_cast<int*>(buf+stripe*warp_stage+8192+swizzle(part,lane/4)+4*(lane%4))=q;
    *reinterpret_cast<int*>(buf+stripe*warp_stage+8192+swizzle(part+2,lane/4)+4*(lane%4))=q;
    if(part==0) *reinterpret_cast<uint4*>(buf+stripe*warp_stage+8192+512+lane*16)={};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __shared__ float2 sums[Stripes][4][8];
    float d[Steps][4]={};
    #pragma unroll
    for(int i=0;i<Steps;i++) {
        unsigned at=base+i*warp_stage;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for(int k=0;k<4;k++) multiply64(d[i],descriptor(at+k*32),descriptor(at+8192+k*32));
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int i=0;i<Steps;i++) {
        if(lane%4==part/2)
            sums[stripe][block(i,part)][lane/4]={part%2?d[i][1]:d[i][0],part%2?d[i][3]:d[i][2]};
    }
    __syncthreads();
    if(part || lane>=8) return;
    float g=0,u=0;
    #pragma unroll
    for(int k=0;k<4;k++) {
        float2 v=sums[stripe][k][lane];
        float c=factors[k]*reinterpret_cast<const float*>(&ds)[k];
        g=fmaf(v.x,c,g);
        u=fmaf(v.y,c,u);
    }
    w.terms[rank*hidden+row+lane]=rounded(g);
    w.terms[rank*hidden+row+lane+8]=rounded(u);
}

inline cudaError_t launch_warp(cudaStream_t stream,const int8_t *x,const float *xs,const int *ids,
                              Panel r,Panel s,Workspace ws,float *mid=nullptr) {
    if(mid && ws.m==1 && ws.bf16_shared && ws.extra.mid && !ws.extra.gu && ids==ws.sorted) {
        warp_decode_gate_local<<<dim3(8,64+first_shared),128,4*warp_stage,stream>>>(ids,r,ws,mid);
        return dependent(stream,dim3(8,64+next_shared),128,2*warp_stage,warp_decode_down_local,ids,r,ws,mid);
    }
    int count=ws.m*(ws.bf16_shared?routes:total);
    auto gate=ws.extra.mid?warp_decode_gate<true>:warp_decode_gate<false>;
    gate<<<decode_grid(ws,count,width/8,true),128,4*warp_stage,stream>>>(x,xs,ids,r,s,ws);
    auto err=dependent(stream,count,128,0,ws.bf16_shared?quant_mid128<true,true>:quant_mid128<true>,
                       reinterpret_cast<float4*>(ws.terms),reinterpret_cast<int*>(ws.hq),ws.hs);
    if(err!=cudaSuccess) return err;
    auto down=ws.extra.gu?warp_decode_down<true>:warp_decode_down<false>;
    return dependent(stream,decode_grid(ws,count,hidden/32,false),128,2*warp_stage,down,ids,r,s,ws);
}
