// Compare the single-token router, BF16 shared SwiGLU and routed
// activations against the unchanged Hopper grid, including graph reuse.
#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/routing.cuh"
#include "../../perence-a100/kernels/hyper.cuh"
inline void check(cudaError_t rc) {check_cuda(rc);}
#include "../kernels/shared_bf16.cuh"
#include <cstring>
namespace {
namespace ex=hopper::experts;
struct Output {
    Buffer<BF> mid{512};
    Buffer<float> low{256},raw{1},scores{8};
    Buffer<unsigned char> workspace{ex::bytes(1)};
    ex::Workspace ws=ex::layout(workspace.p,1,true);
    cudaGraphExec_t graph{};
};
template<typename T> void same(const char *name,T *a,T *b,int n) {
    for(int j=0;j<n;j++) if(std::memcmp(a+j,b+j,sizeof(T))) {
        std::fprintf(stderr,"FAIL %s at %d %a vs %a\n",name,j,float(a[j]),float(b[j]));
        std::exit(6);
    }
}
}
int main(int argc,char**) {
    Buffer<BF> input(2048),router(256*2048),gu(1024*2048),gate(2048);
    Buffer<float> x(2048);
    for(size_t i=0;i<gu.n;i++)gu[i]=BF(sample(i+17)*0.17f);
    for(size_t i=0;i<gate.n;i++)gate[i]=BF(sample(i+30));
    for(size_t i=0;i<router.n;i++)router[i]=BF(sample(i+721)*0.11f);
    cudaStream_t s;
    check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Output out[2];
    for(int k=0;k<2;k++) {
        auto &a=out[k];
        auto kernel=k?hopper::shared_single<true>:hopper::shared_single<false>;
        check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        check_cuda(cudaMemsetAsync(a.ws.tiles,0,sizeof(int),s));
        check_cuda(hopper::dependent(s,98,512,0,kernel,input.p,router.p,gu.p,a.low.p,
                   a.mid.p,a.ws,x.p,gate.p,a.raw.p,a.scores.p));
        cudaGraph_t g;
        check_cuda(cudaStreamEndCapture(s,&g));
        check_cuda(cudaGraphInstantiate(&a.graph,g,0));check_cuda(cudaGraphDestroy(g));
    }
    auto &a=out[0],&b=out[1];
    for(int i=0;i<64;i++) {
        // Ties, signed zero, mixed signs, just one hot channel, and
        // dense inputs whose low FP32 bits are lost on conversion.
        for(int j=0;j<2048;j++) {
            x[j]=i==0?0.f:i==1?(j%2?-0.f:0.f):i<16?float(j==i):sample(i*2048+j);
            input[j]=BF(x[j]);
        }
        for(int k=0;k<2;k++) {
            check_cuda(cudaMemsetAsync(out[k].workspace.p,k?0xb4:0xa3,out[k].workspace.n,s));
            check_cuda(cudaGraphLaunch(out[k].graph,s));
        }
        check_cuda(cudaStreamSynchronize(s));
        same("packed",a.low.p,b.low.p,256);
        same("shared",a.mid.p,b.mid.p,512);
        same("raw",a.raw.p,b.raw.p,1);
        same("scores",a.scores.p,b.scores.p,8);
        same("ids",a.ws.sorted,b.ws.sorted,8);
        same("x",ex::routed_input(a.ws),ex::routed_input(b.ws),2048);
        same("scales",ex::routed_scales(a.ws),ex::routed_scales(b.ws),16);
        if(a.ws.tiles[0].x!=32 || b.ws.tiles[0].x!=32)return 5;
        if(!i)for(int j=0;j<8;j++)if(b.ws.sorted[j]!=j)return 4;
    }
    if(argc>1) {
        cudaEvent_t start,end;
        check_cuda(cudaEventCreate(&start));check_cuda(cudaEventCreate(&end));
        float ms[2][15];
        for(int i=-1;i<15;i++)for(int v=0;v<2;v++){
            int k=(i+1+v)%2;
            check_cuda(cudaEventRecord(start,s));
            for(int r=0;r<192;r++)check_cuda(cudaGraphLaunch(out[k].graph,s));
            check_cuda(cudaEventRecord(end,s));check_cuda(cudaEventSynchronize(end));
            if(i>=0)check_cuda(cudaEventElapsedTime(ms[k]+i,start,end));
        }
        std::printf("single shared / us");
        for(auto &t:ms){std::sort(t,t+15);std::printf(" %.3f",t[7]*1000/192);}
        std::puts("");
        check_cuda(cudaEventDestroy(start));check_cuda(cudaEventDestroy(end));
    }
    for(auto &o:out)check_cuda(cudaGraphExecDestroy(o.graph));
    check_cuda(cudaStreamDestroy(s));
    std::puts("PASS official BF16 shared, scores, packed keys, IDs, activations and scales");
}
