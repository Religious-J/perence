#pragma once
#include <cstring>
#include "prompt_project.cuh"

namespace hopper {

// Both projections read the same BF16 activation. Each row CTA
// keeps the exact shared-gate FMA and warp reduction order. Reorder the
// same values in shared memory for two 128-column groups per warp.
__global__ void route_packed(const float *logits,float *scores,const BF *input,const BF *w,
                             float *gate,experts::Workspace ws,int *ids) {
    const int t=threadIdx.x,b=blockIdx.x;
    if(b>=ws.m) {
        const int row=(b-ws.m)*8+t/32;
        if(row<ws.m) best_eight<false,true>(logits,ids,scores,t%32,row);
        return;
    }
    __shared__ float4 values[512];
    __shared__ float sums[8];
    float acc=0;
    #pragma unroll
    for(int j=0;j<8;j++) {
        const int i=t+j*256;
        float x=float(input[b*2048+i]);
        acc=fmaf(x,float(w[i]),acc);
        reinterpret_cast<float*>(values)[i]=x;
    }
    acc=warp_sum(acc);
    if(t%32==0) sums[t/32]=acc;
    __syncthreads();
    if(t<32) {
        const float sum=warp_sum(t<8?sums[t]:0.f);
        if(!t) gate[b]=sum;
    }
    auto *q=reinterpret_cast<int*>(experts::routed_input(ws));
    auto *scale=experts::routed_scales(ws);
    #pragma unroll
    for(int k=0;k<2;k++) {
        int i=t+k*256;
        experts::pack_group<true>(values[i],q,scale,b*512+i,true);
    }
}

// The main stream owns router logits, sorting and the first eight rows of
// terms per token. The side stream writes only the shared expert's last m
// rows. execute() waits on join before either form of the final reduction.
struct SharedBatch {
    bool enabled=false;
    cudaStream_t side{};
    cudaEvent_t ready{},done{};
    cublasHandle_t handle{};

    SharedBatch()=default;
    SharedBatch(const SharedBatch&)=delete;
    SharedBatch &operator=(const SharedBatch&)=delete;
    ~SharedBatch() {
        if(side)cudaStreamSynchronize(side);
        if(handle)cublasDestroy(handle);
        if(done)cudaEventDestroy(done);
        if(ready)cudaEventDestroy(ready);
        if(side)cudaStreamDestroy(side);
    }

    void init(Device &d,bool supported,const char *flag) {
        if(!supported || (flag && !std::strcmp(flag,"0")))return;
        if(flag && std::strcmp(flag,"1"))
            throw std::invalid_argument("PERENCE_H20_SHARED_BATCH must be 0 or 1");
        check(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
        // No stream switching on the primary handle, including during capture.
        check(cublasCreate(&handle));
        // Accumulate in FP32 even when the GEMM writes its result as BF16.
        check(cublasSetMathMode(handle,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        check(cublasSetStream(handle,side));
        check(cublasSetWorkspace(handle,d.alloc<uint8_t>(32<<20),32<<20));
        enabled=true;
    }

    // Small router and selection grids otherwise contend with the
    // shared projection. Let them finish first on this range of H20
    // batches. The shared work still overlaps grouping and both GEMMs.
    static bool after_route(int m) { return m>=40 && m<=256; }

    bool use(int m) const {
        return enabled && m>32;
    }

    void launch(Device &d,experts::Routes &plan,experts::Workspace ws,const Layer &l,
                const float *x,float *low,float *gu,float *out,float *scores,float *gate,int *ids) {
        const int m=ws.m;
        const auto *input=d.bf_input+256*m;
        // Both streams read input. The original serial activation at offset
        // zero aliases it. Use 512 words per row beyond the packed input.
        auto *mid=d.bf_input+(256+2048)*m;
        // Round logits before Top-8 and pack each 128-column input group.
        // The normal grouped launcher still sorts the eight routed IDs.
        const bool late=after_route(m);
        auto select=[&]{
            route_packed<<<m+(m+7)/8,256,0,d.stream>>>(low,scores,input,l.shared,gate,ws,ids);
        };
        if(!late) check(cudaEventRecord(ready,d.stream));
        a100_project(d,x,l.router,low,m,256);
        if(late) {
            select();
            check(cudaEventRecord(ready,d.stream));
        }
        check(cudaStreamWaitEvent(side,ready));
        if(experts::packed_batch(m,plan.h20_batch)) {
            // Both consumers round their input to BF16 before use. Store
            // those values directly and keep all nine Down outputs adjacent.
            auto *up=reinterpret_cast<BF*>(gu);
            auto *down=reinterpret_cast<BF*>(ws.terms)+m*experts::routes*experts::hidden;
            check(prompt_project(handle,input,l.shared_gu.bf16,up,m,1024,2048));
            shared_prefill<false><<<m*2,256,0,side>>>(up,nullptr,mid);
            check(prompt_project(handle,mid,l.shared_down.bf16,down,m,2048,512));
        } else {
            Device::gemm_bf_on(handle,input,l.shared_gu.bf16,gu,m,1024,2048);
            shared_prefill<false><<<m*2,256,0,side>>>(gu,nullptr,mid);
            Device::gemm_bf_on(handle,mid,l.shared_down.bf16,out,m,2048,512);
        }
        check(cudaEventRecord(done,side));
        plan.join=done;
        if(!late)select();
        plan.input_ready=true;
    }
};
}
