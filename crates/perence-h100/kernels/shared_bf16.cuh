#pragma once

#include <cuda/atomic>
#include <cstdlib>
#include <cstring>

namespace hopper {

enum class Schedule { Serial, Stream, Cta, Down, Split };

struct SharedSchedule {
    Schedule mode=Schedule::Serial;
    cudaStream_t side{};
    cudaEvent_t ready{},done{};

    bool verify4_grouped=true;

    bool use_grouped(int m,bool verify_single,bool official) const {
        return verify4_grouped && m==4 && verify_single && official && mode==Schedule::Down;
    }

    void configure(const char *s) {
        const char *v=std::getenv("PERENCE_MOE_VERIFY4_GROUPED");
        verify4_grouped=!v || !std::strcmp(v,"1");
        if(!verify4_grouped && std::strcmp(v,"0"))
            throw std::invalid_argument("PERENCE_MOE_VERIFY4_GROUPED must be 0 or 1");
        if(!s || !std::strcmp(s,"serial")) mode=Schedule::Serial;
        else if(!std::strcmp(s,"stream")) mode=Schedule::Stream;
        else if(!std::strcmp(s,"cta")) mode=Schedule::Cta;
        else if(!std::strcmp(s,"down")) mode=Schedule::Down;
        else if(!std::strcmp(s,"split")) mode=Schedule::Split;
        else throw std::invalid_argument("PERENCE_MOE_SCHEDULE must be serial, stream, cta, down or split");
        if((mode==Schedule::Stream || mode==Schedule::Split) && !side) {
            check(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
            check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
        }
    }
    ~SharedSchedule() {
        if(side) cudaStreamSynchronize(side);
        if(done) cudaEventDestroy(done);
        if(ready) cudaEventDestroy(ready);
        if(side) cudaStreamDestroy(side);
    }
};

// Use a joint 96-CTA grid or run the 32 router and 64 shared CTAs
// independently. Each row tile covers 8 or 16 input tokens.
enum class Projection { Both, Router, Only };
template<bool Double,Projection Part>
__global__ void shared_decode(const float *x,const BF *router,const BF *gu,
                              float *low,BF *mid,int m) {
    constexpr int W=16, rows=Double?16:8;
    int warp=threadIdx.x/32,lane=threadIdx.x%32,group=lane/4;
    int row=int(blockIdx.y)*rows+group, k=warp*32+(lane%4)*8;
    auto *a=x+min(row,m-1)*2048+k;
    auto *b=x+min(row+8,m-1)*2048+k;
    bool route=Part==Projection::Router || (Part==Projection::Both && blockIdx.x<32);
    int col=(int(blockIdx.x)-(Part==Projection::Both && !route?32:0))*8;
    auto *w=(route?router:gu)+(col+group)*2048+k;
    auto g=hc80::dot<2048,W,Double>(a,w,b);
    float4 u{};
    if(!route) u=hc80::dot<2048,W,Double>(a,w+512*2048,b);
    g=hc80::reduce<W,Double>(g,lane,warp);
    col+=2*(lane%4);
    if(route) {
        if(!warp && row<m) {
            low[row*256+col]=float(BF(g.x));
            low[row*256+col+1]=float(BF(g.y));
            if constexpr(Double) if(row+8<m) {
                low[(row+8)*256+col]=float(BF(g.z));
                low[(row+8)*256+col+1]=float(BF(g.w));
            }
        }
        return;
    }
    // hc80::reduce reuses its static scratch for the two projections.
    __syncthreads();
    u=hc80::reduce<W,Double>(u,lane,warp);
    if(!warp && row<m) {
        auto product=[](float g,float u) { return BF(swish(float(BF(g)))*float(BF(u))); };
        mid[row*512+col]=product(g.x,u.x);
        mid[row*512+col+1]=product(g.y,u.y);
        if constexpr(Double) if(row+8<m) {
            mid[(row+8)*512+col]=product(g.z,u.z);
            mid[(row+8)*512+col+1]=product(g.w,u.w);
        }
    }
}

__device__ __forceinline__ float verify_top8(const float *low,int *ids,int lane);
__device__ __forceinline__ void verify_scores(float v,float *scores,int lane);

// The single-row HC already packed its result. Read the two weight
// panels before waiting for it, then reuse one activation for Gate and Up.
template<bool Paired>
__global__ __launch_bounds__(512,2)
void shared_single(const BF *input,const BF *router,const BF *gu,float *low,BF *mid,experts::Workspace ws,
                   const float *x,const BF *gate_w,float *raw,float *scores) {
    int t=threadIdx.x,lane=t%32,warp=t/32;
    if(blockIdx.x>=96) {
        cudaGridDependencySynchronize();
        if(blockIdx.x==96) {
            float4 v=reinterpret_cast<const float4*>(x)[t];
            experts::pack_group(v,reinterpret_cast<int*>(experts::routed_input(ws)),
                                experts::routed_scales(ws),t,true);
        } else {
            __shared__ float partial[8];
            float z=0;
            if(t<256) {
                #pragma unroll
                for(int i=0;i<8;i++) z=fmaf(float(BF(x[t+i*256])),float(gate_w[t+i*256]),z);
                z=warp_sum(z);
                if(!lane) partial[warp]=z;
            }
            __syncthreads();
            if(!warp) {
                z=warp_sum(t<8?partial[t]:0.f);
                if(!t) raw[0]=z;
            }
        }
        return;
    }
    bool route=blockIdx.x<32;
    int col=(route?blockIdx.x:blockIdx.x-32)*8;
    int k=warp*32+(lane%4)*8;
    auto *w=(route?router:gu)+(col+lane/4)*2048+k;
    // Leave one of four panels until after the wait. This reduces the
    // simultaneous weight traffic with the preceding HC projection.
    constexpr int Early=3;
    uint4 gate[4],up[4]={};
    #pragma unroll
    for(int i=0;i<Early;i++) {
        gate[i]=__ldcs(reinterpret_cast<const uint4*>(w+i*512));
        if(!route) up[i]=__ldcs(reinterpret_cast<const uint4*>(w+512*2048+i*512));
    }
    cudaGridDependencySynchronize();
    float4 g{},u{};
    #pragma unroll
    for(int i=0;i<4;i++) {
        auto v=hc80::fetch16(input+k+i*512);
        if(i>=Early) {
            gate[i]=__ldcs(reinterpret_cast<const uint4*>(w+i*512));
            if(!route) up[i]=__ldcs(reinterpret_cast<const uint4*>(w+512*2048+i*512));
        }
        if constexpr(Paired) {
            // M holds eight Gate and eight Up channels, N broadcasts
            // the single input. Each dot retains the same 16 K stripes.
            hc80::mma(g,{gate[i].x,up[i].x,gate[i].y,up[i].y},v.x,v.y);
            hc80::mma(g,{gate[i].z,up[i].z,gate[i].w,up[i].w},v.z,v.w);
        } else {
            hc80::mma(g,{v.x,0,v.y,0},gate[i].x,gate[i].y);
            hc80::mma(g,{v.z,0,v.w,0},gate[i].z,gate[i].w);
            if(!route) {
                hc80::mma(u,{v.x,0,v.y,0},up[i].x,up[i].y);
                hc80::mma(u,{v.z,0,v.w,0},up[i].z,up[i].w);
            }
        }
    }
    if constexpr(Paired) {
        __shared__ float2 sums[16][8];
        if(lane%4==0) sums[warp][lane/4]={g.x,g.z};
        __syncthreads();
        if(warp) return;
        if(t<8) {
            auto d=sums[0][t];
            #pragma unroll
            for(int i=1;i<16;i++) {
                auto v=sums[i][t];
                d.x+=v.x; d.y+=v.y;
            }
            col+=t;
            if(route) low[col]=__uint_as_float(bf16_key(float(BF(d.x)),col));
            else mid[col]=BF(swish(float(BF(d.x)))*float(BF(d.y)));
        }
    } else {
        __shared__ float4 sums[16][4];
        if(lane<4) sums[warp][lane]={g.x,g.y,u.x,u.y};
        __syncthreads();
        if(warp) return;
        if(t<4) {
            #pragma unroll
            for(int i=1;i<16;i++) {
                float4 v=sums[i][t];
                g.x+=v.x; g.y+=v.y;
                u.x+=v.z; u.y+=v.w;
            }
            col+=2*t;
            if(route) {
                *reinterpret_cast<float2*>(low+col)={__uint_as_float(bf16_key(float(BF(g.x)),col)),
                                                    __uint_as_float(bf16_key(float(BF(g.y)),col+1))};
            } else {
                mid[col]=BF(swish(float(BF(g.x)))*float(BF(u.x)));
                mid[col+1]=BF(swish(float(BF(g.y)))*float(BF(u.y)));
            }
        }
    }
    if(!route) return;
    // Release all 32 partial rows before the final warp reads low.
    // No CTA spins, so occupancy cannot deadlock the grid.
    __syncwarp();
    int ticket=0;
    if(!t) {
        cuda::atomic_ref<int,cuda::thread_scope_device> counter(ws.tiles[0].x);
        ticket=counter.fetch_add(1,cuda::memory_order_acq_rel);
    }
    if(__shfl_sync(0xffffffff,ticket,0)==31) {
        __syncwarp();
        if constexpr(Paired) verify_scores(verify_top8(low,ws.sorted,t),scores,t);
        else best_eight<true>(low,ws.sorted,scores,t,0);
    }
}

template<Projection Part>
inline void project_shared(cudaStream_t stream,const float *x,const BF *router,const BF *gu,
                           float *low,BF *mid,int m) {
    constexpr int blocks=Part==Projection::Both?96:Part==Projection::Only?64:32;
    if(m<=8) shared_decode<false,Part><<<blocks,512,0,stream>>>(x,router,gu,low,mid,m);
    else shared_decode<true,Part><<<dim3(blocks,(m+15)/16),512,0,stream>>>(x,router,gu,low,mid,m);
}

inline void schedule_decode(SharedSchedule &schedule,cudaStream_t stream,experts::Routes &dispatch,
                            const float *x,const BF *router,const BF *gu,const BF *down,
                            float *low,BF *mid,float *out,int m) {
    auto mode=schedule.mode;
    if(mode==Schedule::Stream || mode==Schedule::Split) {
        if(mode==Schedule::Split)
            project_shared<Projection::Both>(stream,x,router,gu,low,mid,m);
        // Fork after the producer of x (or mid). execute() joins on the
        // origin stream after routed Down and before either form of reduce.
        check(cudaEventRecord(schedule.ready,stream));
        check(cudaStreamWaitEvent(schedule.side,schedule.ready));
        if(mode==Schedule::Stream)
            project_shared<Projection::Only>(schedule.side,x,router,gu,low,mid,m);
        hc80::run<512,4>(schedule.side,mid,down,out,m,2048);
        check(cudaEventRecord(schedule.done,schedule.side));
        dispatch.join=schedule.done;
        if(mode==Schedule::Stream)
            project_shared<Projection::Router>(stream,x,router,gu,low,mid,m);
    } else if(mode==Schedule::Cta) {
        project_shared<Projection::Router>(stream,x,router,gu,low,mid,m);
        dispatch.extra={x,gu,down,mid};
    } else {
        project_shared<Projection::Both>(stream,x,router,gu,low,mid,m);
        if(mode==Schedule::Down) dispatch.extra={nullptr,nullptr,down,mid};
        else hc80::run<512,4>(stream,mid,down,out,m,2048);
    }
}

template<bool Router=true,class Input=float>
__global__ void shared_prefill(const Input *gu,float *low,BF *mid) {
    int i=blockIdx.x*256+threadIdx.x;
    int j=i+(i/512)*512;
    mid[i]=BF(swish(float(BF(gu[j])))*float(BF(gu[j+512])));
    if constexpr(Router)
        if(blockIdx.x%2==0) low[i/512*256+threadIdx.x]=float(BF(low[i/512*256+threadIdx.x]));
}


// For four tokens, one warp holds all 4*8 assignments. Compact by
// first occurrence, writing the original rank so reduction stays Top-8 ordered.
__device__ __forceinline__ void plan_warp(int id,int lane,int *sorted,int4 *tiles) {
    unsigned peers=__match_any_sync(0xffffffff,id);
    int first=__ffs(peers)-1;
    int count=__popc(peers);
    // An expert occurs at most once in each Top-8. Count one bit per
    // occurrence in the preceding groups instead of a five-step warp scan.
    bool leader=lane==first;
    unsigned before=(1u<<first)-1;
    unsigned one=__ballot_sync(0xffffffff,leader);
    unsigned two=__ballot_sync(0xffffffff,leader && count>=2);
    unsigned three=__ballot_sync(0xffffffff,leader && count>=3);
    unsigned four=__ballot_sync(0xffffffff,leader && count==4);
    int slot=__popc(one&before);
    int base=(slot+__popc(two&before))+(__popc(three&before)+__popc(four&before));
    // Keep the full rank mask for Gate/Up. Down still needs sorted[]
    // to scatter into the original Top-8 slots.
    if(leader)tiles[1+slot]=make_int4(id,base,count,int(peers));
    if(!lane)tiles[0]=make_int4(__popc(one),0,0,0);
    sorted[base+__popc(peers&((1u<<lane)-1))]=lane;
}

// The FP32 row router cannot fit a complete score and an ID in one
// 32-bit key. Consecutive lanes own consecutive groups of eight experts.
// Pop only the lowest winning lane, even on an all-equal input.
__device__ __forceinline__ void row_top8(const float *low,int *ids,float *scores,int lane,int b) {
    auto row=reinterpret_cast<const float4*>(low+b*256+8*lane);
    float4 a=row[0],c=row[1];
    float x[8]={a.x,a.y,a.z,a.w,c.x,c.y,c.z,c.w};
    unsigned k[8];
    int id[8];
    #pragma unroll
    for(int j=0;j<8;j++) {
        unsigned u=__float_as_uint(x[j]);
        k[j]=x[j]==0?0x80000000u:(u>>31?~u:u^0x80000000u);
        id[j]=lane*8+j;
    }
    auto order=[&](int l,int r) {
        bool swap=k[l]<k[r] || (k[l]==k[r] && id[l]>id[r]);
        int a=id[l],b=id[r];
        id[l]=swap?b:a;id[r]=swap?a:b;
        unsigned hi=max(k[l],k[r]),lo=min(k[l],k[r]);
        k[l]=hi;k[r]=lo;
    };
    order(0,2);order(1,3);order(4,6);order(5,7);
    order(0,4);order(1,5);order(2,6);order(3,7);
    order(0,1);order(2,3);order(4,5);order(6,7);
    order(2,4);order(3,5);order(1,4);order(3,6);
    order(1,2);order(3,4);order(5,6);
    unsigned selected=0;
    int source=0;
    #pragma unroll
    for(int r=0;r<8;r++) {
        unsigned high=__reduce_max_sync(0xffffffff,k[0]);
        int owner=__ffs(__ballot_sync(0xffffffff,k[0]==high))-1;
        int at=__shfl_sync(0xffffffff,id[0],owner);
        if(lane==r) {selected=high;source=at;}
        #pragma unroll
        for(int j=0;j<7;j++)if(lane==owner) {
            k[j]=k[j+1];
            id[j]=id[j+1];
        }
        if(lane==owner) k[7]=0;
    }
    if(lane<8)ids[b*8+lane]=source;
    float top=__uint_as_float(selected>>31?selected^0x80000000u:~selected);
    float highest=__shfl_sync(0xffffffff,top,0);
    float prob=lane<8?__expf(top-highest):0.f;
    float sum=warp_sum(prob);
    if(lane<8)scores[b*8+lane]=prob/sum;
}

// Native row FP8 routes on unrounded FP32 scores. Keep the 16 dot
// partials and their order. The last of 32 projection CTAs owns Top-8.
// A second set of CTAs computes the shared gate and per-token E4M3 input.
template<int Rows>
__global__ void row_router(const BF *input,const BF *router,float *low,experts::Workspace ws,
                           const float *x,const BF *gate,float *raw,float *scores,int8_t *q,float *xs) {
    int t=threadIdx.x,lane=t%32,warp=t/32,group=lane/4;
    if(blockIdx.x>=32) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        return shared_gate(blockIdx.x-32,t,x,gate,raw,q,xs);
    }
    int col=blockIdx.x*8,k=warp*32+(lane%4)*8;
    auto w=router+(col+group)*2048+k;
    uint4 early[4];
    #pragma unroll
    for(int i=0;i<4;i++) early[i]=__ldcs(reinterpret_cast<const uint4*>(w+i*256));
    asm volatile("griddepcontrol.wait;" ::: "memory");
    auto row=input+min(Rows-1,group)*2048+k;
    float4 d[2]{};
    #pragma unroll
    for(int i=0;i<8;i++) {
        auto b=i<4?early[i]:__ldcs(reinterpret_cast<const uint4*>(w+i*256));
        auto a=hc80::fetch16(row+i*256);
        hc80::mma(d[i%2],{a.x,0,a.y,0},b.x,b.y);
        hc80::mma(d[i%2],{a.z,0,a.w,0},b.z,b.w);
    }
    __shared__ float2 partial[16][Rows*4];
    if(group<Rows) {
        partial[warp][lane]={d[0].x,d[0].y};
        partial[warp+8][lane]={d[1].x,d[1].y};
    }
    __shared__ int ticket,ids[Rows*8];
    __syncthreads();
    if(!warp) {
        if(group<Rows) {
            float2 v=partial[0][lane];
            #pragma unroll
            for(int j=1;j<16;j++) {
                v.x+=partial[j][lane].x;
                v.y+=partial[j][lane].y;
            }
            *reinterpret_cast<float2*>(low+group*256+col+2*(lane%4))=v;
        }
        __syncwarp();
        if(!t) {
            cuda::atomic_ref<int,cuda::thread_scope_device> done(ws.tiles[0].x);
            ticket=done.fetch_add(1,cuda::memory_order_acq_rel);
        }
    }
    __syncthreads();
    if(ticket!=31) return;
    if constexpr(Rows==1) {
        if(!warp) row_top8(low,ws.sorted,scores,lane,0);
    } else {
        if(warp<4) row_top8(low,ids,scores,lane,warp);
        __syncthreads();
        if(!warp) plan_warp(ids[lane],lane,ws.sorted,ws.tiles);
    }
}

inline cudaError_t route_rows(cudaStream_t s,const BF *input,const BF *router,float *low,
                              experts::Workspace ws,const float *x,const BF *gate,float *raw,
                              float *scores,int8_t *q,float *xs) {
    if((ws.m!=1 && ws.m!=4) || ws.bf16_shared) return cudaErrorInvalidValue;
    auto kernel=ws.m==1?row_router<1>:row_router<4>;
    return dependent(s,32+ws.m,256,0,kernel,input,router,low,ws,x,gate,raw,scores,q,xs);
}

// Each packed key includes the BF16 score and the tie-breaking expert ID.
// Sort the eight keys of each lane once. Each warp maximum pops just one
// queue, even when the winning lane supplies all eight experts.
__device__ __forceinline__ float verify_top8(const float *low,int *ids,int lane) {
    const auto *p=reinterpret_cast<const uint4*>(low);
    uint4 a=p[lane],b=p[lane+32];
    unsigned k[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    auto order=[](unsigned &x,unsigned &y) {
        unsigned hi=max(x,y),lo=min(x,y);
        x=hi;
        y=lo;
    };
    order(k[0],k[2]); order(k[1],k[3]); order(k[4],k[6]); order(k[5],k[7]);
    order(k[0],k[4]); order(k[1],k[5]); order(k[2],k[6]); order(k[3],k[7]);
    order(k[0],k[1]); order(k[2],k[3]); order(k[4],k[5]); order(k[6],k[7]);
    order(k[2],k[4]); order(k[3],k[5]);
    order(k[1],k[4]); order(k[3],k[6]);
    order(k[1],k[2]); order(k[3],k[4]); order(k[5],k[6]);

    unsigned selected=0;
    #pragma unroll
    for(int r=0;r<8;r++) {
        unsigned high=__reduce_max_sync(0xffffffff,k[0]);
        if(lane==r) selected=high;
        bool pop=k[0]==high;
        #pragma unroll
        for(int j=0;j<7;j++) if(pop) k[j]=k[j+1];
        if(pop) k[7]=0;
    }
    if(lane<8) ids[lane]=0xffff-(selected&0xffff);
    return lane<8?bf16_score(selected):0.f;
}

__device__ __forceinline__ void verify_scores(float v,float *scores,int lane) {
    float high=__shfl_sync(0xffffffff,v,0);
    float value=lane<8?__expf(v-high):0.f;
    float sum=warp_sum(value);
    if(lane<8) scores[lane]=value/sum;
}

struct VerifyRoute {
    experts::Workspace ws;
    const float *x;
    const BF *gate;
    float *raw,*scores;
};

// Four CTAs pack the block-scaled inputs, four compute the BF16 shared gate.
__device__ __forceinline__ void verify_aux(VerifyRoute plan,int b,int t) {
    if(b<4) {
        int i=b*512+t;
        auto v=reinterpret_cast<const float4*>(plan.x)[i];
        experts::pack_group(v,reinterpret_cast<int*>(experts::routed_input(plan.ws)),
                            experts::routed_scales(plan.ws),i,true);
        return;
    }
    __shared__ float partial[8];
    float z=0;
    if(t<256) {
        #pragma unroll
        for(int i=0;i<8;i++)
            z=fmaf(float(BF(plan.x[(b-4)*2048+t+i*256])),float(plan.gate[t+i*256]),z);
        z=warp_sum(z);
        if(!(t%32)) partial[t/32]=z;
    }
    __syncthreads();
    if(t<32) {
        z=warp_sum(t<8?partial[t]:0.f);
        if(!t) plan.raw[b-4]=z;
    }
}

// The preceding HC resets tiles[0].x before publishing its activations.
// Each router CTA publishes 4 rows of 8 keys. Only the last arrival
// processes the four Top-8s. No CTA spins on another CTA.
__device__ __forceinline__ void verify_finish(VerifyRoute plan,const float *low,int t) {
    __shared__ int ticket,ids[32];
    int lane=t%32,warp=t/32;
    if(!warp) {
        __syncwarp();
        if(!t) {
            cuda::atomic_ref<int,cuda::thread_scope_device> done(plan.ws.tiles[0].x);
            ticket=done.fetch_add(1,cuda::memory_order_acq_rel);
        }
    }
    __syncthreads();
    if(ticket!=31) return;
    float v=0.f;
    if(warp<4) v=verify_top8(low+warp*256,ids+warp*8,lane);
    __syncthreads();
    // The group plan only needs IDs. The four score warps can normalize now.
    if(warp==4) plan_warp(ids[lane],lane,plan.ws.sorted,plan.ws.tiles);
    if(warp<4) verify_scores(v,plan.scores+warp*8,lane);
}

// In four-row verification the M operand can hold eight Gate channels and
// eight Up channels. The N operand contains the four tokens. Both halves
// retain the original 16 K partitions, BF16 boundaries and reduction order.
__device__ __forceinline__ void verify_projection(const BF *input,const BF *weights,
                                                  float *low,BF *mid,VerifyRoute plan,
                                                  int col,int k,bool route) {
    constexpr int Early=2;
    int t=threadIdx.x,lane=t%32,warp=t/32;
    uint4 gate[4],up[4]={};
    auto fetch=[&](int i) {
        gate[i]=__ldcs(reinterpret_cast<const uint4*>(weights+i*512));
        if(!route) up[i]=__ldcs(reinterpret_cast<const uint4*>(weights+512*2048+i*512));
    };
    #pragma unroll
    for(int i=0;i<Early;i++) fetch(i);
    cudaGridDependencySynchronize();
    float4 d{};
    #pragma unroll
    for(int i=0;i<4;i++) {
        auto x=hc80::fetch16(input+min(lane/4,3)*2048+k+i*512);
        if(i>=Early) fetch(i);
        hc80::mma(d,{gate[i].x,up[i].x,gate[i].y,up[i].y},x.x,x.y);
        hc80::mma(d,{gate[i].z,up[i].z,gate[i].w,up[i].w},x.z,x.w);
    }
    __shared__ float4 partial[16][16];
    if(lane%4<2) partial[warp][lane/4*2+lane%4]=d;
    __syncthreads();
    if(t<16) {
        d=partial[0][t];
        #pragma unroll
        for(int i=1;i<16;i++) {
            auto v=partial[i][t];
            d.x+=v.x; d.y+=v.y; d.z+=v.z; d.w+=v.w;
        }
        int ch=col+t/2,row=2*(t%2);
        if(route) {
            low[row*256+ch]=__uint_as_float(bf16_key(float(BF(d.x)),ch));
            low[(row+1)*256+ch]=__uint_as_float(bf16_key(float(BF(d.y)),ch));
        } else {
            mid[row*512+ch]=BF(swish(float(BF(d.x)))*float(BF(d.z)));
            mid[(row+1)*512+ch]=BF(swish(float(BF(d.y)))*float(BF(d.w)));
        }
    }
    if(route) verify_finish(plan,low,t);
}

// Gate and Up read identical packed activations. Use the preceding mix's
// BF16 tile and reduce both 16-way partials in the same order as shared_decode.
template<bool Route>
__global__ __launch_bounds__(512,2) void shared_verify(const BF *input,const BF *router,const BF *gu,
                                                        float *low,BF *mid,int m,VerifyRoute plan) {
    int t=threadIdx.x,lane=t%32,warp=t/32,row=lane/4;
    if constexpr(Route) {
        cudaTriggerProgrammaticLaunchCompletion();
        if(blockIdx.x>=96) {
            cudaGridDependencySynchronize();
            return verify_aux(plan,blockIdx.x-96,t);
        }
    }
    bool route=blockIdx.x<32;
    int col=(route?blockIdx.x:blockIdx.x-32)*8;
    int k=warp*32+(lane%4)*8;
    auto *w=(route?router:gu)+(col+row)*2048+k;
    if constexpr(Route) {
        verify_projection(input,w,low,mid,plan,col,k,route);
    } else {
        constexpr int Early=2;
        uint4 gate[4],up[4];
        #pragma unroll
        for(int i=0;i<Early;i++) {
            gate[i]=__ldcs(reinterpret_cast<const uint4*>(w+i*512));
            if(!route) up[i]=__ldcs(reinterpret_cast<const uint4*>(w+512*2048+i*512));
        }
        cudaGridDependencySynchronize();
        float4 g{},u{};
        #pragma unroll
        for(int i=0;i<4;i++) {
            auto v=hc80::fetch16(input+min(row,m-1)*2048+k+i*512);
            if(i>=Early) {
                gate[i]=__ldcs(reinterpret_cast<const uint4*>(w+i*512));
                if(!route) up[i]=__ldcs(reinterpret_cast<const uint4*>(w+512*2048+i*512));
            }
            hc80::mma(g,{v.x,0,v.y,0},gate[i].x,gate[i].y);
            hc80::mma(g,{v.z,0,v.w,0},gate[i].z,gate[i].w);
            if(!route) {
                hc80::mma(u,{v.x,0,v.y,0},up[i].x,up[i].y);
                hc80::mma(u,{v.z,0,v.w,0},up[i].z,up[i].w);
            }
        }
        __shared__ float4 sums[16][16];
        if(row<m) sums[warp][lane]={g.x,g.y,u.x,u.y};
        __syncthreads();
        if(t<4*m) {
            #pragma unroll
            for(int i=1;i<16;i++) {
                float4 v=sums[i][t];
                g.x+=v.x; g.y+=v.y;
                u.x+=v.z; u.y+=v.w;
            }
            col+=2*(lane%4);
            if(route) {
                float a=float(BF(g.x)),b=float(BF(g.y));
                *reinterpret_cast<float2*>(low+row*256+col)={a,b};
            } else {
                mid[row*512+col]=BF(swish(float(BF(g.x)))*float(BF(u.x)));
                mid[row*512+col+1]=BF(swish(float(BF(g.y)))*float(BF(u.y)));
            }
        }
    }
}

inline cudaError_t project_verify(cudaStream_t s,const BF *input,const BF *router,const BF *gu,
                                   float *low,BF *mid,int m) {
    return dependent(s,96,512,0,shared_verify<false>,input,router,gu,low,mid,m,VerifyRoute{});
}
inline cudaError_t project_route_four(cudaStream_t s,const BF *input,const BF *router,const BF *gu,
                                      float *low,BF *mid,experts::Workspace ws,const float *x,
                                      const BF *gate,float *raw,float *scores) {
    return dependent(s,104,512,0,shared_verify<true>,input,router,gu,low,mid,4,
                     VerifyRoute{ws,x,gate,raw,scores});
}
}
