#pragma once
#include "fp8.cuh"
// Hopper BF16 or E4M3 KV. Preserve the FP32 accumulation order of
// grouped<true> with four dense or 32 selected-group partitions.
namespace sparse80 {
// Graphs are reused across input lengths, so the window decision is part of
// the key. Existing target shape ids use less than 63 bits.
inline constexpr bool verify_window(int batch,int len,int tail,int pos) {
    return batch==1 && len>=1 && len<=4 && tail==0 && pos>128 && pos<=2051;
}
// Use only when every row has four live partitions. Above 16 rows
// the extra QK/PV blocks cost more than the original grouped attention.
inline constexpr bool batch_window(int batch,int len,int tail,int shortest,int longest) {
    return batch>1 && len>=1 && len<=4 && !tail && batch*len<=16 &&
           shortest>128 && longest<=2051 && (batch*len<=8 || longest>=512);
}
inline constexpr uint64_t window_key(uint64_t shape,bool window) {
    return (shape<<1)|uint64_t(window);
}
constexpr int score_tiles=129; // 512 complete groups of four, plus up to three tokens.
// The final tile can contain a partial four-token group. For an indexed
// strip, lane 0..3 own the physical starts of the four selected groups.
template<bool Indexed>
__device__ __forceinline__ int strip_start(const int *pages,int slot,int i,int n,
                                            const int *selected,int groups) {
    if constexpr(Indexed)return group_start(pages,selected,slot,i,groups,n);
    else return physical(pages,slot,i);
}

template<bool Indexed>
__device__ __forceinline__ int strip_row(int start,int row,int valid) {
    if constexpr(Indexed) {
        int base=__shfl_sync(0xffffffff,start,row/4);
        return base+(row<valid?row%4:0);
    } else return start+(row<valid?row:0);
}

template<bool Project=false,class Cache=const BF*,bool Indexed=false>
__global__ void verify_qk(const Row *rows,const int *pages,const float *query,Cache cache,
                          float4 *tiles,float2 *peak,const int *top=nullptr) {
    int b=blockIdx.x/2,h=blockIdx.x%2,i=blockIdx.y*16;
    Row r=rows[b];
    int count=r.pos+1,n=Indexed?2048+count%4:count;
    const int *selected=Indexed?top+b*512:nullptr;
    if(i>=n)return;
    constexpr bool bytes=!std::is_pointer_v<Cache>;
    using Cell=std::conditional_t<bytes,int8_t,BF>;
    __shared__ __align__(128) Cell key[4096];
    int first=strip_start<Indexed>(pages,r.slot,i,n,selected,count/4);
    int lane=threadIdx.x,g=lane/4,x=lane%4;
    float k0=0,k1=0;
    if constexpr(bytes) {
        // One page-aligned K strip. Reuse History's swizzled E4M3 layout
        // without staging the V half, which belongs to the next grid.
        auto kv=cache+256*h;
        int col=lane%16;
        float scale=kv.scales[strip_row<Indexed>(first,col,n-i)*4];
        #pragma unroll
        for(int j=0;j<16;j+=2) {
            int row=j+lane/16;
            int src=strip_row<Indexed>(first,row,n-i);
            __pipeline_memcpy_async(key+row*256+(col^(row%8))*16,
                                    kv.bytes+size_t(src)*1024+col*16,16);
        }
        __pipeline_commit();
        k0=__shfl_sync(0xffffffff,scale,g);
        k1=__shfl_sync(0xffffffff,scale,g+8);
    } else stage16<!Indexed>(key,cache+256*h,first,n-i);
    // V and the page map are stable. The next grid can stage V before QK ends.
    if constexpr(Project)cudaTriggerProgrammaticLaunchCompletion();
    auto *q=query+b*4096+(h*8+g)*256+2*x;
    uint4 data[16];
    #pragma unroll
    for(int j=0;j<16;++j) {
        if constexpr(Project) {
            auto &v=data[j];
            asm volatile("ld.global.ca.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(q+j*16+2*x):"memory");
        } else {
            uint2 a=parts(q+j*16),v=parts(q+j*16+8);
            data[j]={a.x,v.x,a.y,v.y};
        }
    }
    __pipeline_wait_prior(0);
    __syncwarp();
    float4 score{};
    #pragma unroll
    for(int j=0;j<16;++j){
        uint4 k;
        if constexpr(bytes) k=Cache::get_key(key,j,k0,k1);
        else k=load16<false>(key,j);
        mma(score,k,data[j].x,data[j].y);
        mma(score,k,data[j].z,data[j].w);
    }
    score=scaled(score,.0625f);
    if(i+g>=n)score.x=score.y=-CUDART_INF_F;
    if(i+g+8>=n)score.z=score.w=-CUDART_INF_F;
    int id=blockIdx.x*score_tiles+blockIdx.y;
    tiles[32*id+lane]=score;
    float u=fmaxf(score.x,score.z),v=fmaxf(score.y,score.w);
    #pragma unroll
    for(int d=16;d>=4;d/=2) {
        u=fmaxf(u,__shfl_xor_sync(0xffffffff,u,d));
        v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,d));
    }
    if(!g)peak[id*4+x]={u,v};
}

template<int Cols,bool Indexed>
__device__ __forceinline__ void verify_v_stage(BF *to,const BF *v,const int *pages,int slot,
                                             int i,int n,int begin,const int *selected,int groups) {
    if(i<n) {
        int lane=threadIdx.x,row=lane/2,c=lane%2;
        int first=strip_start<Indexed>(pages,slot,i,n,selected,groups);
        int offset=strip_row<Indexed>(first,row,n-i);
        #pragma unroll
        for(int j=0;j<Cols;j++) {
            int col=2*(begin+j)+c;
            auto dst=to+j*256+row*16+(c^((row/4)&1))*8;
            __pipeline_memcpy_async(dst,v+size_t(offset)*1024+col*8,16);
        }
    }
    __pipeline_commit();
}
__device__ __forceinline__ uint4 verify_v_read(const BF *tile) {
    int lane=threadIdx.x,row=lane%8+(lane/16)*8,c=(lane/8)&1;
    auto p=tile+row*16+(c^((row/4)&1))*8;
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                 :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(unsigned(__cvta_generic_to_shared(p))));
    return v;
}
// For E4M3 each warp needs a 16x16 V strip and one FP32 scale per
// token. Keep the scales in the same async group as the data.
template<int Cols>
struct alignas(128) VBytes {
    int8_t data[Cols*256];
    float scales[16];
};

template<int Cols,bool Indexed,class Cache>
__device__ __forceinline__ void verify_v_stage(VBytes<Cols> &to,Cache v,const int *pages,int slot,
                                             int i,int n,int begin,const int *selected,int groups) {
    if(i<n) {
        int lane=threadIdx.x,row=lane%16;
        int first=strip_start<Indexed>(pages,slot,i,n,selected,groups);
        int offset=strip_row<Indexed>(first,row,n-i);
        if(lane<16) {
            #pragma unroll
            for(int j=0;j<Cols;j++)
                __pipeline_memcpy_async(to.data+j*256+row*16,
                                        v.bytes+size_t(offset)*1024+(begin+j)*16,16);
        } else __pipeline_memcpy_async(to.scales+row,v.scales+offset*4,4);
    }
    __pipeline_commit();
}

template<bool Project=false,class Cache=const BF*,int Cols=1,bool Indexed=false>
__global__ void verify_pv(const Row *rows,const int *pages,Cache cache,const float4 *tiles,
                          const float2 *peak,float *output,float2 *stats,const int *top=nullptr) {
    constexpr int Parts=Indexed?32:4,Step=16*Parts,Depth=4;
    int b=blockIdx.x/2,h=blockIdx.x%2,start=blockIdx.y*16,begin=blockIdx.z*Cols;
    Row r=rows[b];
    int count=r.pos+1,n=Indexed?2048+count%4:count;
    const int *selected=Indexed?top+b*512:nullptr;
    if(start>=n)return;
    int lane=threadIdx.x,g=lane/4,x=lane%4,head=h*8+x*2;
    auto v=cache+512+h*256;
    constexpr bool bytes=!std::is_pointer_v<Cache>;
    using Tile=std::conditional_t<bytes,VBytes<Cols>,BF[Cols*256]>;
    __shared__ __align__(128) Tile slot[Depth];
    #pragma unroll
    for(int j=0;j<Depth;j++)verify_v_stage<Cols,Indexed>(slot[j],v,pages,r.slot,start+Step*j,n,begin,selected,count/4);
    if constexpr(Project) {
        cudaTriggerProgrammaticLaunchCompletion();
        asm volatile("griddepcontrol.wait;":::"memory");
    }
    // The projected path must not let the compiler hoist score reads above the wait.
    auto ld4=[&](int i){
        if constexpr(!Project)return tiles[i];
        float4 v;
        asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(tiles+i):"memory");
        return v;
    };
    auto ld2=[&](int i){
        if constexpr(!Project)return peak[i];
        float2 v;
        asm volatile("ld.global.ca.v2.f32 {%0,%1},[%2];":"=f"(v.x),"=f"(v.y):"l"(peak+i):"memory");
        return v;
    };
    float z0=0,z1=0,p0=-CUDART_INF_F,p1=-CUDART_INF_F;
    float4 out[Cols]={};
    int ring=0;
    int base=blockIdx.x*score_tiles+start/16;
    // Fetch scores for the following tile before consuming this one.
    auto next=ld4(base*32+lane);
    auto hi=ld2(base*4+x);
    #pragma unroll 2
    for(int i=start;i<n;i+=Step) {
        int id=blockIdx.x*score_tiles+i/16;
        auto score=next;auto best=hi;
        if(i+Step<n){next=ld4((id+Parts)*32+lane);hi=ld2((id+Parts)*4+x);}
        float m0=fmaxf(p0,best.x),m1=fmaxf(p1,best.y);
        float f0=__expf(p0-m0),f1=__expf(p1-m1);
        float a=__expf(score.x-m0),b0=__expf(score.y-m1);
        float c=__expf(score.z-m0),d=__expf(score.w-m1);
        z0=fmaf(z0,f0,a+c);z1=fmaf(z1,f1,b0+d);
        p0=m0;p1=m1;
        uint2 a0=packed(a,b0),a1=packed(c,d);
        uint4 weights={transpose8(a0.x),transpose8(a1.x),transpose8(a0.y),transpose8(a1.y)};
        __pipeline_wait_prior(Depth-1);__syncwarp();
        #pragma unroll
        for(int j=0;j<Cols;j++) {
            uint4 values;
            if constexpr(bytes) {
                auto &tile=slot[ring];
                auto *s=tile.scales+2*x;
                values=Cache::transposed_value(tile.data+j*256+(lane%16)*16,s[0],s[1],s[8],s[9]);
            } else values=verify_v_read(slot[ring]+j*256);
            auto &o=out[j];
            o.x*=f0;o.y*=f1;o.z*=f0;o.w*=f1;
            mma(o,values,weights.x,weights.y);
            mma(o,values,weights.z,weights.w);
        }
        __syncwarp();
        verify_v_stage<Cols,Indexed>(slot[ring],v,pages,r.slot,i+Step*Depth,n,begin,selected,count/4);
        ring=(ring+1)%Depth;
    }
    int first=(b*16+head)*Parts+blockIdx.y,second=first+Parts;
    if(!begin) {
        #pragma unroll
        for(int d=16;d>=4;d/=2) {
            z0+=__shfl_xor_sync(0xffffffff,z0,d);
            z1+=__shfl_xor_sync(0xffffffff,z1,d);
        }
        if(!g) {stats[first]={p0,z0};stats[second]={p1,z1};}
    }
    #pragma unroll
    for(int j=0;j<Cols;j++) {
        // The byte transpose pairs adjacent channels. BF16 ldmatrix
        // instead pairs the low and high halves of the 16-column tile.
        int k=16*(begin+j)+(bytes?2*g:g);
        auto o=out[j];
        if constexpr(bytes) {
            *reinterpret_cast<float2*>(output+first*256+k)={o.x,o.z};
            *reinterpret_cast<float2*>(output+second*256+k)={o.y,o.w};
        } else {
            output[first*256+k]=o.x;output[second*256+k]=o.y;
            output[first*256+k+8]=o.z;output[second*256+k+8]=o.w;
        }
    }
}

// Every row in this short window has four live partitions. Prefetch the
// gate from QKV, then consume the partition results in the original order.
__device__ __forceinline__ float merged4(const float *qkv,const float *partial,const float2 *stats) {
    int t=threadIdx.x,r=blockIdx.x;
    cudaTriggerProgrammaticLaunchCompletion();
    auto z=logistic(qkv[(r/16)*9216+(r%16)*512+256+t]);
    asm volatile("griddepcontrol.wait;":::"memory");
    float a[4];
    #pragma unroll
    for(int j=0;j<4;j++) asm volatile("ld.global.ca.f32 %0,[%1];":"=f"(a[j]):"l"(partial+(r*4+j)*256+t):"memory");
    __shared__ float scales[4];
    if(t<32) {
        float2 v={-CUDART_INF_F,0.f};
        if(t<4)asm volatile("ld.global.ca.v2.f32 {%0,%1},[%2];":"=f"(v.x),"=f"(v.y):"l"(stats+r*4+t):"memory");
        float best=v.x;
        #pragma unroll
        for(int j=16;j>0;j>>=1) best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,j));
        float s=__expf(v.x-best);
        float d=warp_sum(s*v.y);
        if(t<4) scales[t]=s/d;
    }
    __syncthreads();
    float x=0;
    #pragma unroll
    for(int j=0;j<4;j++)x=fmaf(scales[j],a[j],x);
    return x*z;
}

__global__ void verify_merge4(const float *qkv,const float *partial,const float2 *stats,BF *out) {
    out[blockIdx.x*256+threadIdx.x]=merged4(qkv,partial,stats);
}

// Do not round the gate output before the per-token activation scale is computed.
__global__ void row_merge4(const float *qkv,const float *partial,const float2 *stats,float *out) {
    out[blockIdx.x*256+threadIdx.x]=merged4(qkv,partial,stats);
}

inline constexpr bool indexed_window(int batch,int len,int tail,int max_pos) {
    // All rows need 32 partitions. A step crossing group 512 uses the
    // original path because the first rows still use a dense prefix.
    return batch==1 && len>=1 && len<=4 && !tail && max_pos-len>=2051;
}

template<class Cache>
__global__ void save_indexed(const Row *rows,const int *pages,const float *qkv,
        const BF *qn,const BF *kn,float *query,Cache cache,float *ix,const BF *iqn,
        const BF *ikn,BF *raw,BF *keys,int len) {
    if(blockIdx.x<18)return write_qkv<true>(rows,pages,qkv,qn,kn,query,cache);
    write_index(rows,pages,ix,iqn,ikn,raw,keys,len,640,blockIdx.x-18);
}

// Preserve the sparse projection's 32 interleaved 16-token streams.
// The selected groups are consumed exactly as returned by launch_index.
template<int Cols,class Cache,class Out>
inline cudaError_t indexed_verify(cudaStream_t s,const Row *rows,const int *pages,const float *qkv,
        const float *query,Cache cache,const int *top,Out *out,int m,float *scratch) {
    constexpr int Parts=32;
    static_assert(Cols>=1 && 16%Cols==0);
    auto *stats=reinterpret_cast<float2*>(scratch+m*16*Parts*256);
    auto *tiles=reinterpret_cast<float4*>(stats+m*16*Parts);
    auto *peak=reinterpret_cast<float2*>(tiles+m*2*score_tiles*32);
    verify_qk<true,Cache,true><<<dim3(m*2,score_tiles),32,0,s>>>(rows,pages,query,cache,tiles,peak,top);
    auto rc=hopper::dependent(s,dim3(m*2,Parts,16/Cols),32,0,verify_pv<true,Cache,Cols,true>,
                              rows,pages,cache,tiles,peak,scratch,stats,top);
    if(rc!=cudaSuccess)return rc;
    merge<<<m*16,256,0,s>>>(rows,qkv,scratch,stats,out,Parts);
    return cudaGetLastError();
}

template<class Out,class Cache>
inline cudaError_t project_short(cudaStream_t s,const Row *rows,const int *pages,const float *qkv,
        const BF *qn,const BF *kn,float *query,Cache cache,const float *ix,const BF *ikn,
        BF *raw,BF *blocks,Out *out,int m,float *scratch,int len) {
    // The compressor must never pool index rows from neighboring sequences.
    // Size each view by the live rows, including on a one-row CUDA graph.
    auto *stats=reinterpret_cast<float2*>(scratch+m*16*4*256);
    auto *tiles=reinterpret_cast<float4*>(stats+m*16*4);
    auto *peak=reinterpret_cast<float2*>(tiles+m*2*score_tiles*32);
    save_heads<true><<<dim3(19,m),128,0,s>>>(rows,pages,qkv,qn,kn,query,cache,ix,ikn,raw,blocks,len);
    verify_qk<true><<<dim3(m*2,score_tiles),32,0,s>>>(rows,pages,query,cache,tiles,peak);
    auto rc=hopper::dependent(s,dim3(m*2,4,16),32,0,verify_pv<true,Cache>,rows,pages,cache,tiles,peak,scratch,stats,static_cast<const int*>(nullptr));
    if(rc!=cudaSuccess)return rc;
    if constexpr(std::is_same_v<Out,BF>)
        return hopper::dependent(s,m*16,256,0,verify_merge4,qkv,scratch,stats,out);
    else
        return hopper::dependent(s,m*16,256,0,row_merge4,qkv,scratch,stats,out);
}

template<class Out>
inline cudaError_t short_verify(cudaStream_t s,const Row *rows,const int *pages,const float *qkv,
                         const float *query,const BF *cache,Out *out,int m,float *scratch) {
    auto *stats=reinterpret_cast<float2*>(scratch+m*16*4*256);
    auto *tiles=reinterpret_cast<float4*>(stats+m*16*4);
    auto *peak=reinterpret_cast<float2*>(tiles+m*2*score_tiles*32);
    verify_qk<<<dim3(m*2,score_tiles),32,0,s>>>(rows,pages,query,cache,tiles,peak);
    verify_pv<<<dim3(m*2,4,16),32,0,s>>>(rows,pages,cache,tiles,peak,scratch,stats);
    merge<<<m*16,256,0,s>>>(rows,qkv,scratch,stats,out,4);
    return cudaGetLastError();
}
}
