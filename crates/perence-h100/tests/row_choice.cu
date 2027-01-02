// Keep native row-router scores in FP32. Resolve ties using the actual
// expert ID, including when one lane produces the entire Top-8.
#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/routing.cuh"
#include "../../perence-a100/kernels/hyper.cuh"
inline void check(cudaError_t status) {check_cuda(status);}
#include "../kernels/shared_bf16.cuh"
#include <cstring>
#include <numeric>
#include <random>

namespace {
template<int Mode>
__global__ void rank_logits(const float *x,int *ids,float *scores) {
    int lane=threadIdx.x%32,b=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if constexpr(!Mode) best_eight(x,ids,scores,lane,b);
    else hopper::row_top8(x,ids,scores,lane,b);
}

constexpr int N=2048,Plans=2;
float from_bits(unsigned b) {
    float v;
    std::memcpy(&v,&b,sizeof(v));
    return v;
}
}

int main(int argc,char**) {
    Buffer<float> x(N*256),scores(Plans*N*8);
    Buffer<int> ids(Plans*N*8);
    std::mt19937 rng(1123);
    for(int i=0;i<N;i++)for(int j=0;j<256;j++) {
        unsigned rand=rng();
        float v;
        if(i<32) v=(j/8==i?1.f:-2.f);
        else if(i==32)v=j%2?-0.f:0.f;
        else if(i==33)v=-float(255-j);
        else if(i==34)v=from_bits(0x3f800000u+j);
        else if(i==35)v=from_bits(0xbf810000u+255-j);
        else if(i<68) v=j/8==i-36?from_bits(0x3f000000u+(j%3)):-4.f;
        else if(i<100) v=float((i*j)%7-6);
        else if(i<1000)v=from_bits(0x40d00000u+(rand%37));
        else v=sample(i*256+j)*32.f;
        x[i*256+j]=v;
    }
    cudaStream_t s;check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    cudaEvent_t begin,end;
    check_cuda(cudaEventCreate(&begin));check_cuda(cudaEventCreate(&end));
    for(int n:{1,4,N}) {
        int threads=std::min(n,4)*32;
        cudaGraphExec_t graph[Plans];
        for(int v=0;v<Plans;v++){
            auto kernel=v==0?rank_logits<0>:rank_logits<1>;
            cudaGraph_t g;
            check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            for(int repeat=0;repeat<64;repeat++){
                int offset=n==N?0:(repeat*31%(N-n));
                kernel<<<n*32/threads,threads,0,s>>>(x.p+offset*256,ids.p+(v*N+offset)*8,scores.p+(v*N+offset)*8);
            }
            check_cuda(cudaStreamEndCapture(s,&g));
            check_cuda(cudaGraphInstantiate(&graph[v],g,0));check_cuda(cudaGraphDestroy(g));
            check_cuda(cudaGraphLaunch(graph[v],s));check_cuda(cudaStreamSynchronize(s));
        }
        if(n==N) for(int i=0;i<n;i++){
            int rank[256];std::iota(rank,rank+256,0);
            std::stable_sort(rank,rank+256,[&](int a,int b){return x[i*256+a]>x[i*256+b];});
            for(int v=0;v<Plans;v++)for(int j=0;j<8;j++){
                int k=(v*N+i)*8+j;
                if(ids[k]!=rank[j] || !std::isfinite(scores[k]) ||
                   std::memcmp(scores.p+i*8+j,scores.p+k,sizeof(float))){
                    std::fprintf(stderr,"FAIL row=%d mode=%d position=%d id=%d expected=%d prob=%a vs %a\n",
                                  i,v,j,ids[k],rank[j],scores[k],scores[i*8+j]);return 1;
                }
            }
        }
        if(argc>1) {
            float ms[Plans][11];
            for(int r=-1;r<11;r++) for(int v=0;v<Plans;v++){
                int id=(r+1+v)%Plans;
                check_cuda(cudaEventRecord(begin,s));
                for(int j=0;j<8;j++)check_cuda(cudaGraphLaunch(graph[id],s));
                check_cuda(cudaEventRecord(end,s));check_cuda(cudaEventSynchronize(end));
                if(r>=0)check_cuda(cudaEventElapsedTime(ms[id]+r,begin,end));
            }
            std::printf("N=%d rank us",n);
            for(auto &t:ms){std::sort(t,t+11);std::printf(" %.3f",t[5]*1000/512);}
            std::puts("");
        }
        for(auto g:graph)check_cuda(cudaGraphExecDestroy(g));
    }
    check_cuda(cudaEventDestroy(begin));check_cuda(cudaEventDestroy(end));
    check_cuda(cudaStreamDestroy(s));
    std::puts("PASS row FP32 scores, IDs, signed zero, ties and one-ULP gaps");
}
