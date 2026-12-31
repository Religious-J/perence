// Ensure packed BF16 projections preserve the existing attention reduction:
// four partials for verifier/short prompts, one dense stream for longer packs.
#include "check.cuh"
#include "../../perence-a100/kernels/attention.cuh"
#include "../kernels/packed_prefill.cuh"
#include <cstring>

namespace {
__global__ void rounded(const float *x,BF *y) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    y[i]=BF(x[i]);
}
constexpr int Max=2560,Slots=8,Pages=8,Capacity=Slots*Pages*256*1024;
__global__ void init(BF *p,float *q,int size,int seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size){
        unsigned x=(i+seed)*0x85ebca6bu;
        x=(x^(x>>13))*0xc2b2ae35u;
        p[i]=BF((int(x>>16)-32768)*0x1p-15f);
        if(q)q[i]=float(p[i]);
    }
}
}
int main() {
    cudaStream_t s;
    check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Buffer<Row> rows(Max);
    Buffer<int> pages(Slots*4096),top(Max*512);
    Buffer<BF> cache(Capacity),raw(Max*9216),ref(Max*4096+32),packed(Max*4096+32);
    Buffer<float> x(Max*9216),query(Max*4096),old(Max*4096),expand(Max*4096),scratch(128*70000);
    // Distinct pages for each slot.
    for(int i=0;i<Slots*Pages;i++)pages[(i/Pages)*4096+i%Pages]=(i*13+59)%(Pages*Slots);
    init<<<Capacity/256,256,0,s>>>(cache.p,nullptr,Capacity,365);
    init<<<Max*36,256,0,s>>>(raw.p,x.p,Max*9216,84);
    check_cuda(cudaStreamSynchronize(s));
    for(int i=0;i<Max*4096;i++)query[i]=sample(i+12);
    const int bytes=sparse80::short_bytes<BF*,BF>();
    if(!bytes)return 3;
    struct Case {int head,groups,len;};
    for(auto c:{Case{0,2,1024},Case{1,1,1024},Case{96,2,512},Case{97,4,512},Case{120,3,608},
                Case{128,1,1536},Case{512,2,1024}}){
        int n=c.head,tail=c.groups*c.len,m=n+tail;
        for(int i=0;i<n;i++)rows[i]={0,129+i,0,0,0,0,-1,0};
        for(int i=0;i<tail;i++) {
            int slot=i/c.len+1;
            rows[n+i]={slot,i%c.len+(slot*115)%501,0,0,0,0,-1,0};
        }
        std::fill_n(packed.p,m*4096+32,BF(17.f));
        if(n)sparse80::short_attention(s,rows.p,pages.p,x.p,query.p,cache.p,top.p,old.p,n,scratch.p);
        if(tail<=1024)sparse80::short_attention(s,rows.p+n,pages.p,x.p+n*9216,query.p+n*4096,
                                    cache.p,top.p+n*512,old.p+n*4096,tail,scratch.p);
        else launch_attention(s,rows.p+n,pages.p,x.p+n*9216,query.p+n*4096,cache.p,top.p+n*512,
                               old.p+n*4096,tail,c.len,512,scratch.p);
        rounded<<<16*m,256,0,s>>>(old.p,ref.p);
        hopper::packed_qsa(s,rows.p,pages.p,raw.p,query.p,cache.p,top.p,packed.p,n,tail,c.len,
                           bytes,expand.p,scratch.p);
        check_cuda(cudaStreamSynchronize(s));
        for(int i=0;i<m*4096;i++)
            if(!std::isfinite(float(ref[i]))||std::memcmp(&ref[i],&packed[i],sizeof(BF))){
                std::fprintf(stderr,"FAIL QSA head=%d group=%dx%d i=%d expected=%a got=%a\n",
                         n,c.groups,c.len,i,float(ref[i]),float(packed[i]));
                return 1;
            }
        for(int i=0;i<32;i++)if(float(packed[m*4096+i])!=17.f)return 2;
        std::printf("PASS BF16 QSA head=%d group=%dx%d\n",n,c.groups,c.len);
    }
    check_cuda(cudaStreamDestroy(s));
}
