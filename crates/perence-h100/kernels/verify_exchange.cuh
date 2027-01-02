#pragma once
#include "../../perence-a100/kernels/primitives.cuh"
#include <cstring>

// Fixed addresses for one synchronous greedy request. Each engine owns its
// buffer until all plans are destroyed. No request pointer enters a graph.
struct alignas(64) DecodeRow {
    Row row;
    alignas(64) BF features[2048];
    alignas(64) int tokens[4];
};

struct DecodeExchange {
    DecodeRow *host{},*mapped{};
    cudaStream_t stream{};
    bool draft=false;
    bool use(int count,int tail,int outputs,int mode,int batch=1) const {
        if(!mapped || batch!=1 || tail || outputs!=count) return false;
        return draft ? mode==9 && (count==3 || count==4) : mode==1 && count==1;
    }
    int *output(int *normal,int count,int tail,int outputs,int mode,int batch) const {
        return use(count,tail,outputs,mode,batch)?mapped->tokens:normal;
    }
    bool propose(int batch,int steps,bool sample,bool shortlist) const {
        return mapped && draft && batch==1 && steps>=1 && steps<=3 && !sample && !shortlist;
    }
    void stage(const Row *input,const BF *ng,int m) {
        for(int i=0;i<m;i++) {
            host[i].row=input[i];
            std::memcpy(host[i].features,ng+i*2048,sizeof(host[i].features));
        }
    }
    void read(void *output,int n) const {
        std::memcpy(output,host->tokens,n*sizeof(int));
    }
    size_t bytes() const {return (draft?4:1)*sizeof(DecodeRow);}
    void setup(cudaStream_t s,bool verify=false) {
        stream=s;
        draft=verify;
        void *p=nullptr;
        auto rc=cudaHostAlloc(&p,bytes(),cudaHostAllocMapped);
        if(rc==cudaErrorMemoryAllocation || rc==cudaErrorNotSupported) {
            cudaGetLastError();
            return;
        }
        check(rc);
        host=static_cast<DecodeRow*>(p);
        void *alias=nullptr;
        rc=cudaHostGetDevicePointer(&alias,host,0);
        if(rc==cudaErrorNotSupported) {
            cudaGetLastError();
            return;
        }
        check(rc);
        mapped=static_cast<DecodeRow*>(alias);
    }
    ~DecodeExchange() {
        if(host) {
            // On an exception a kernel can still have an outstanding access.
            cudaStreamSynchronize(stream);
            explicit_bzero(host,bytes());
            cudaFreeHost(host);
        }
    }
};

__global__ void decode_embeddings(const DecodeRow *input,const BF *weight,const float *vision,
                                  Row *rows,BF *ngrams,float *x) {
    static_assert(sizeof(Row)==32 && sizeof(BF)==2);
    int t=threadIdx.x,rid=blockIdx.y;
    input+=rid;
    rows+=rid;
    ngrams+=rid*2048;
    x+=rid*8192;
    // Stage the next PLE lookup in parallel with the eight embedding tiles.
    if(blockIdx.x==8) {
        reinterpret_cast<uint4*>(ngrams)[t]=reinterpret_cast<const uint4*>(input->features)[t];
        if(!t) *rows=input->row;
        return;
    }
    int c=blockIdx.x*256+t;
    Row r=input->row;
    float v=r.vision<0?float(weight[size_t(r.token)*2048+c]):vision[size_t(r.vision)*2048+c];
    #pragma unroll
    for(int i=0;i<4;i++) x[i*2048+c]=v;
}
