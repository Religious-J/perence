// Native per-channel FP8 must keep row scaling, rather than block-128
// scaling. Check per-route terms and intermediate bytes before reduction.
#include "check.cuh"
#include "../kernels/experts.cuh"
#include <cstring>

namespace ex=hopper::experts;
namespace {
constexpr int Hidden=2048,Width=512,Routes=8,Layers=40,Max=2;
constexpr size_t Gate=2*Width*Hidden,Down=Width*Hidden;
constexpr int Experts=256;

__global__ void init_bytes(int8_t *dst,unsigned n,unsigned seed) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        unsigned v=(i+seed)*0x85ebca6b;
        v=(v^(v>>13))*0xc2b2ae35;
        dst[i]=static_cast<int8_t>((v&128)|((v>>17)%126));
    }
}

struct Graph {
    cudaGraphExec_t g=nullptr;
    template<class F> void build(cudaStream_t s,F run) {
        cudaGraph_t raw;
        check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        run();check_cuda(cudaStreamEndCapture(s,&raw));
        check_cuda(cudaGraphInstantiate(&g,raw,0));check_cuda(cudaGraphDestroy(raw));
    }
    float time(cudaStream_t s) {
        cudaEvent_t a,b;
        check_cuda(cudaEventCreate(&a));check_cuda(cudaEventCreate(&b));
        for(int i=0;i<4;i++)check_cuda(cudaGraphLaunch(g,s));
        check_cuda(cudaEventRecord(a,s));
        for(int i=0;i<24;i++)check_cuda(cudaGraphLaunch(g,s));
        check_cuda(cudaEventRecord(b,s));check_cuda(cudaEventSynchronize(b));
        float ms;check_cuda(cudaEventElapsedTime(&ms,a,b));
        check_cuda(cudaEventDestroy(a));check_cuda(cudaEventDestroy(b));
        return 1000.f*ms/24;
    }
    ~Graph(){if(g)cudaGraphExecDestroy(g);}
};

template<class T>
void compare(const T *a,const T *b,int n,const char *label,int m) {
    for(int i=0;i<n;i++)if(!std::isfinite(float(a[i])) || std::memcmp(a+i,b+i,sizeof(T))){
        std::fprintf(stderr,"FAIL %s m=%d i=%d %a vs %a\n",label,m,i,float(a[i]),float(b[i]));
        std::exit(1);
    }
}
}

int main(int argc,char **) {
    cudaStream_t s;
    check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    const int all=Layers*Max;
    Buffer<int8_t> gate(Gate*(Experts+1)),down(Down*(Experts+1)),x(all*Hidden);
    Buffer<float> gs(2*Width*(Experts+1)),ds(Hidden*(Experts+1)),xs(all);
    Buffer<float> scores(all*Routes),bias(all),ref(all*Hidden),got(all*Hidden);
    Buffer<int> ids(all*Routes);
    size_t bytes=(ex::bytes(Max)+255)&~size_t(255);
    Buffer<unsigned char> regular(Layers*bytes),direct(Layers*bytes);
    for(int i=0;i<int(gs.n);i++)gs[i]=(sample(i+103)+1.01f)*0.0013f;
    for(int i=0;i<int(ds.n);i++)ds[i]=(sample(i+976)+1.01f)*0.0011f;
    for(int i=0;i<all;i++) {
        bias[i]=sample(i+15)*5.f;
        xs[i]=(sample(i+151)+1.01f)*0.004f;
    }
    for(int i=0;i<all*Routes;i++)scores[i]=(sample(i+22)+1.f)/8.f;
    init_bytes<<<gate.n/256,256,0,s>>>(gate.p,gate.n,153);
    init_bytes<<<down.n/256,256,0,s>>>(down.p,down.n,911);
    init_bytes<<<x.n/256,256,0,s>>>(x.p,x.n,731);
    check_cuda(cudaStreamSynchronize(s));
    for(int m:{1,2}){
        auto run=[&](bool warp,int layer) {
            int i=m*layer;
            ex::Routes plan{ids.p+i*Routes};
            plan.h20_row=warp;
            auto *scratch=(warp?direct.p:regular.p)+bytes*layer;
            auto out=(warp?got.p:ref.p)+i*Hidden;
            check_cuda(ex::execute(s,x.p+i*Hidden,xs.p+i,plan,scores.p+i*Routes,
                gate.p,gs.p,down.p,ds.p,out,m,scratch,gate.p+Gate*Experts,gs.p+2*Width*Experts,
                down.p+Down*Experts,ds.p+Hidden*Experts,bias.p+i,nullptr));
        };
        Graph a,b;
        a.build(s,[&]{for(int i=0;i<Layers;i++)run(false,i);});
        b.build(s,[&]{for(int i=0;i<Layers;i++)run(true,i);});
        for(int kind=0;kind<3;kind++){
            for(int i=0;i<m*Layers*Routes;i++) {
                int token=i/Routes;
                int shift=(token/m)*89+((kind==0)?(token%m)*13:kind==1?(token%m)*5:0);
                ids[i]=((i%Routes)*5+shift)&255;
            }
            for(int replay=0;replay<2;replay++){
                if(!replay)for(int i=0;i<Layers;i++){run(false,i);run(true,i);}
                else {check_cuda(cudaGraphLaunch(a.g,s));check_cuda(cudaGraphLaunch(b.g,s));}
                check_cuda(cudaStreamSynchronize(s));
                compare(ref.p,got.p,m*Layers*Hidden,"reduced",m);
                for(int i=0;i<Layers;i++){
                    auto l=ex::layout(regular.p+bytes*i,m);
                    auto r=ex::layout(direct.p+bytes*i,m);
                    compare(l.terms,r.terms,m*9*Hidden,"terms",m);
                    for(int j=0;j<m*9;j++){
                        int rank=j<m*8?l.sorted[j]:j;
                        compare(l.hq+j*Width,r.hq+rank*Width,Width,"activation",m);
                        compare(l.hs+j,r.hs+rank,1,"scale",m);
                    }
                }
            }
            std::printf("PASS row warp m=%d overlap=%d",m,kind);
            if(argc>1) {
                float g=a.time(s),w=b.time(s);
                std::printf(" grouped=%.1f warp=%.1f us per 40 layers",g,w);
            }
            std::puts("");
        }
    }
    check_cuda(cudaStreamDestroy(s));
}
