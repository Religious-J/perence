// Verify the 4-stream HC Up projection, activation, FP32 residual and the
// BF16 copy consumed by the following attention or MoE projection.
#define PERENCE_HOPPER
#include "check.cuh"
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/hyper.cuh"
#include <cstring>

namespace {
constexpr int Rows=8192,Guard=64;
template<class T>
__global__ void fill(T *values,unsigned n,int seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned x=seed+i;
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    values[i]=T(i%2071?(int(x>>16)-32768)*0x1p-16f:0.f);
}

template<class T>
void same(const char *name,T *a,T *b,int n,int m,int id) {
    if(!std::memcmp(a,b,n*sizeof(T)))return;
    for(int i=0;i<n;i++) if(std::memcmp(a+i,b+i,sizeof(T))) {
        std::fprintf(stderr,"FAIL %s m=%d plan=%d offset=%d %a vs %a\n",
                     name,m,id,i,float(a[i]),float(b[i]));
        std::exit(1);
    }
}
}
int main(int argc,char**) {
    cudaStream_t s;check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Buffer<BF> a(Rows*2304+Guard),b(a.n),up(8192*256),norm(8192);
    Buffer<float> x(Rows*8192),stats(Rows*4),ref(Rows*2048+Guard),got(ref.n);
    auto init=[&](auto &v,int seed){fill<<<(v.n+255)/256,256,0,s>>>(v.p,v.n,seed);};
    init(x,98);init(up,3271);init(norm,998);init(stats,106);
    cudaEvent_t begin,end;
    check_cuda(cudaEventCreate(&begin));check_cuda(cudaEventCreate(&end));
    for(int m:{-1,0,1,1024,8193}) {
        if(hopper::prompt_links(s,x.p,b.p,up.p,got.p,m,norm.p,stats.p)!=cudaErrorInvalidValue)
            return 3;
    }
    for(int m:{1025,1088,1153,1536,2048,2056,2112,2216,2305,3072,4096,8191,8192}) {
        init(a,m*89);init(ref,7891);
        check_cuda(cudaMemcpyAsync(b.p,a.p,a.n*sizeof(BF),cudaMemcpyDeviceToDevice,s));
        check_cuda(cudaMemcpyAsync(got.p,ref.p,ref.n*sizeof(float),cudaMemcpyDeviceToDevice,s));
        auto dispatch=[&](int id) {
            if(!id)return hc80::prompt_up<256,false>(s,x.p,a.p,up.p,ref.p,m,norm.p,stats.p);
            if(id==2) {
                check_cuda(hopper::prompt_links<true>(s,x.p,b.p,up.p,nullptr,m,norm.p,stats.p));
                return;
            }
            check_cuda(hopper::prompt_links(s,x.p,b.p,up.p,got.p,m,norm.p,stats.p));
        };
        constexpr int Variants=3;
        cudaGraphExec_t graph[Variants];
        for(int v=0;v<Variants;v++) {
            if(v) {
                check_cuda(cudaMemsetAsync(b.p+m*256,0xff,m*2048*sizeof(BF),s));
                check_cuda(cudaMemsetAsync(got.p,0xff,m*2048*sizeof(float),s));
            }
            dispatch(v);
            check_cuda(cudaStreamSynchronize(s));
            cudaGraph_t g;
            check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            dispatch(v);
            check_cuda(cudaStreamEndCapture(s,&g));
            check_cuda(cudaGraphInstantiate(&graph[v],g,0));check_cuda(cudaGraphDestroy(g));
            if(v) {
                if(v==1)same("float",ref.p,got.p,m*2048+Guard,m,v);
                same("packed",a.p,b.p,m*2304+Guard,m,v);
            }
            check_cuda(cudaGraphLaunch(graph[v],s));check_cuda(cudaStreamSynchronize(s));
            if(v) {
                if(v==1)same("graph float",ref.p,got.p,m*2048+Guard,m,v);
                same("graph packed",a.p,b.p,m*2304+Guard,m,v);
            }
        }
        if(argc>1 && m<=4096) {
            float ms[Variants][7];
            for(int r=-1;r<7;r++)for(int v=0;v<Variants;v++){
                int id=(v+r+1)%Variants;
                check_cuda(cudaEventRecord(begin,s));
                for(int k=0;k<12;k++)check_cuda(cudaGraphLaunch(graph[id],s));
                check_cuda(cudaEventRecord(end,s));check_cuda(cudaEventSynchronize(end));
                if(r>=0)check_cuda(cudaEventElapsedTime(ms[id]+r,begin,end));
            }
            std::printf("m=%d HC up us:",m);
            for(auto &t:ms){std::sort(t,t+7);std::printf(" %.2f",t[3]*1000/12);}
            std::puts("");
        }
        for(auto g:graph)check_cuda(cudaGraphExecDestroy(g));
    }
    check_cuda(cudaEventDestroy(begin));check_cuda(cudaEventDestroy(end));
    check_cuda(cudaStreamDestroy(s));
    std::puts("PASS HC Up graph, FP32, BF16, partial rows and guards");
}
