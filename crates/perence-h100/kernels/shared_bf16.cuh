#pragma once

#include <cstdlib>
#include <cstring>

namespace hopper {

enum class Schedule { Serial, Stream, Cta, Down, Split };

struct SharedSchedule {
    Schedule mode=Schedule::Serial;
    cudaStream_t side{};
    cudaEvent_t ready{},done{};

    void configure(const char *s) {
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

__global__ void shared_prefill(const float *gu,float *low,BF *mid) {
    int i=blockIdx.x*256+threadIdx.x;
    int j=i+(i/512)*512;
    mid[i]=BF(swish(float(BF(gu[j])))*float(BF(gu[j+512])));
    if(blockIdx.x%2==0) low[i/512*256+threadIdx.x]=float(BF(low[i/512*256+threadIdx.x]));
}

}
