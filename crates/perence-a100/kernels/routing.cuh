#pragma once
#include "primitives.cuh"
#include "target.cuh"

inline dim3 a100_route_grid(int m) {
    return dim3(m,m<=32?2:1);
}

// Inputs have already been rounded to BF16. Fold signed zeros together
// and prefer the lowest index on ties.
__device__ __forceinline__ unsigned bf16_key(float x,int id) {
    unsigned b=__float_as_uint(x);
    unsigned k=x==0?0x80000000u:(b>>31?~b:b^0x80000000u);
    return (k&0xffff0000u)|(0xffffu-id);
}

__device__ __forceinline__ float bf16_score(unsigned k) {
    return __uint_as_float(k>>31?(k^0x80000000u)&0xffff0000u:(~k)&0xffff0000u);
}

template<bool Packed=false,bool Round=false>
__device__ __forceinline__ void best_eight(const float *logits,int *ids,float *scores,int t,int b) {
    // The lower 16 bits of each rounded logit are free to break ties by
    // expert ID. This also works for keys already packed by a projection.
    constexpr bool keyed=Packed || Round;
    unsigned keys[8];
    if constexpr(Packed) {
        auto p=reinterpret_cast<const float4*>(logits);
        #pragma unroll
        for(int i=0;i<2;i++) {
            float4 r=p[i*32+t];
            keys[4*i]=__float_as_uint(r.x);
            keys[4*i+1]=__float_as_uint(r.y);
            keys[4*i+2]=__float_as_uint(r.z);
            keys[4*i+3]=__float_as_uint(r.w);
        }
    } else {
        #pragma unroll
        for(int j=0;j<8;j++){
            float v=logits[b*256+t+j*32];
            if constexpr(Round) keys[j]=bf16_key(float(BF(v)),t+j*32);
            else {
                unsigned bits=__float_as_uint(v);
                keys[j]=v==0?0x80000000u:(bits>>31?~bits:bits^0x80000000u);
            }
        }
    }
    float top=0.f;
    #pragma unroll
    for(int r=0;r<8;r++) {
        unsigned k=keys[0];
        int id=t;
        #pragma unroll
        for(int j=1;j<8;j++){
            id=keys[j]>k?t+j*32:id;
            k=max(k,keys[j]);
        }
        unsigned high=__reduce_max_sync(0xffffffff,k);
        int best;
        if constexpr(keyed) {
            best=0xffff-(high&0xffff);
        } else best=__reduce_min_sync(0xffffffff,k==high?id:256);
        if(t==r) {
            ids[b*8+r]=best;
            top=keyed?bf16_score(high):__uint_as_float(high>>31?high^0x80000000u:~high);
        }
        #pragma unroll
        for(int j=0;j<8;j++) if(keyed?keys[j]==high:t+32*j==best) keys[j]=0;
    }
    float highest=__shfl_sync(0xffffffff,top,0);
    float prob=t<8?__expf(top-highest):0.f;
    float sum=warp_sum(prob);
    if(t<8) scores[b*8+t]=prob/sum;
}
__device__ __forceinline__ void shared_gate(int b,int t,const float *x,const BF *w,float *raw,int8_t *q,float *scales) {
    __shared__ float sums[8];
    float shared=0,peak=0,a[8];
    #pragma unroll
    for(int j=0;j<8;j++){
        a[j]=x[b*2048+t+j*256];
        if(!q) a[j]=float(BF(a[j]));
        peak=fmaxf(peak,fabsf(a[j]));
        shared=fmaf(a[j],float(w[t+j*256]),shared);
    }
    shared=warp_sum(shared);
    if(t%32==0) sums[t/32]=shared;
    if(q) {
        float scale=q4::dense::peak_scale(q4::dense::block_peak(peak));
        if(t==0) scales[b]=scale;
        float inv=__frcp_rn(scale);
        #pragma unroll
        for(int j=0;j<8;j++) q[b*2048+t+j*256]=q4::dense::quant_byte(a[j],inv);
    } else {
        // The legacy row quantizer provided this barrier for the gate sum.
        __syncthreads();
    }
    if(t>=32) return;
    float total=warp_sum(t<8?sums[t]:0.f);
    if(!t) raw[b]=total;
}

__global__ void router(const float *__restrict__ logits,int *__restrict__ ids,float *__restrict__ scores,
                       const float *__restrict__ x,const BF *__restrict__ w,float *__restrict__ raw,
                       int8_t *__restrict__ q,float *__restrict__ scales) {
    int t=threadIdx.x,b=blockIdx.x;
    if(!blockIdx.y) shared_gate(b,t,x,w,raw,q,scales);
    if(t<32 && (blockIdx.y || gridDim.y==1)) best_eight(logits,ids,scores,t,b);
}

#ifdef PERENCE_HOPPER
namespace hopper {
__global__ void route_eight(const float *__restrict__ logits,float *__restrict__ scores,
                       const float *__restrict__ x,const BF *__restrict__ w,float *__restrict__ raw,
                       int8_t *__restrict__ q,float *__restrict__ scales,int *sorted,int4 *tiles,int m,
                       int8_t *grouped,float *groups,bool direct=false) {
    int t=threadIdx.x,b=blockIdx.x;
    if(b<m) return shared_gate(b,t,x,w,raw,q,scales);
    // Two additional CTAs per token quantize the routed input alongside the shared gate.
    if(b>m) {
        int i=(b-m-1)*256+t;
        float4 v=reinterpret_cast<const float4*>(x)[i];
        experts::pack_group(v,reinterpret_cast<int*>(grouped),groups,i,!q);
        return;
    }
    __shared__ int index[64],counts[256];
    __shared__ int2 prefixes[8];
    int lane=t%32,warp=t/32;
    // A warp per token writes route IDs directly into the existing
    // rank workspace. No histogram, sorted tiles or inverse permutation.
    if((direct || grouped) && experts::warp_rows(m)) {
        if(warp<m) best_eight(logits,sorted,scores,lane,warp);
        return;
    }
    counts[t]=0;
    __syncthreads();
    if(warp<m) {
        best_eight(logits,index,scores,lane,warp);
        if(lane<8) {
            int pos=warp*8+lane;
            int id=index[pos];
            atomicAdd(&counts[id],1);
        }
    }
    __syncthreads();
    int count=counts[t],offset=count;
    unsigned mask=__ballot_sync(0xffffffff,count>0);
    int group=__popc(mask&((1u<<lane)-1));
    #pragma unroll
    for(int i=1;i<32;i*=2) {
        int left=__shfl_up_sync(0xffffffff,offset,i);
        if(lane>=i) offset+=left;
    }
    if(lane==31) prefixes[warp]=make_int2(offset,__popc(mask));
    __syncthreads();
    #pragma unroll
    for(int i=0;i<7;i++) if(i<warp) {
        group+=prefixes[i].y;
        offset+=prefixes[i].x;
    }
    if(t==255)tiles[0]=make_int4(group+(count!=0),0,0,0);
    if(count) {
        offset-=count;
        counts[t]=offset;
        tiles[1+group]=make_int4(t,offset,count,0);
    }
    __syncthreads();
    if(t<m*8)sorted[atomicAdd(&counts[index[t]],1)]=t;
}

// Use separate blocks for the shared gate, 128-wide input scales and Top-8.
// Sorting stays in a separate CTA so repeated experts share their weights.
__global__ void route_input(const float *logits,float *scores,const float *x,const BF *w,float *raw,
                            int8_t *q,float *scales,experts::Workspace ws,int *ids) {
    int t=threadIdx.x,b=blockIdx.x,m=ws.m;
    if(b<m) return shared_gate(b,t,x,w,raw,q,scales);
    if(b<3*m) {
        int i=(b-m)*256+t;
        float4 v=reinterpret_cast<const float4*>(x)[i];
        experts::pack_group(v,reinterpret_cast<int*>(experts::routed_input(ws)),experts::routed_scales(ws),i,!q);
        return;
    }
    int row=(b-3*m)*8+t/32;
    if(row<m) best_eight(logits,ids,scores,t%32,row);
}

inline bool route_plan(cudaStream_t s,const float *logits,float *scores,const float *x,const BF *w,float *raw,
                       int8_t *q,float *scales,experts::Workspace ws,bool block128=false,bool direct=false) {
    if(block128 && ws.m>=9 && ws.m<=32) {
        // ws.hq is free until after Gate/Up. The plan consumes the IDs here
        // before the intermediate activations are quantized on this stream.
        static_assert(experts::total*experts::width>=experts::routes*sizeof(int));
        auto ids=reinterpret_cast<int*>(ws.hq);
        route_input<<<ws.m*3+(ws.m+7)/8,256,0,s>>>(logits,scores,x,w,raw,q,scales,ws,ids);
        q4_plan::plan<8><<<1,256,0,s>>>(ids,ws.sorted,ws.tiles,ws.m*8);
        return true;
    }
    if(ws.m<1 || ws.m>8) return false;
    int blocks=ws.m+1+(block128?ws.m*2:0);
    route_eight<<<blocks,256,0,s>>>(logits,scores,x,w,raw,q,scales,ws.sorted,ws.tiles,ws.m,
                                    block128?experts::routed_input(ws):nullptr,
                                    block128?experts::routed_scales(ws):nullptr,direct);
    return true;
}
}
#endif
