// Compare pre-merge FP32 states and final BF16 outputs across page boundaries.
#include "check.cuh"
#include "../../perence-a100/kernels/attention.cuh"
#include "../kernels/short_verify.cuh"
#include <cstring>

namespace {
constexpr int Slots=4,Pages=9,Stride=Pages*256*1024;
constexpr int Max=4,Words=Max*65536,Layers=16;
using Graph=cudaGraphExec_t;
template<class F> Graph make_graph(cudaStream_t s,F run){
    cudaGraph_t g;Graph e;
    check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));run();
    check_cuda(cudaStreamEndCapture(s,&g));check_cuda(cudaGraphInstantiate(&e,g,0));
    check_cuda(cudaGraphDestroy(g));return e;
}
template<class T> bool exact(const T *a,const T *b,size_t n,const char *which){
    for(size_t i=0;i<n;i++)if(std::memcmp(a+i,b+i,sizeof(T))||!std::isfinite(float(a[i]))) {
        std::fprintf(stderr,"FAIL %s at %zu (%a vs %a)\n",which,i,float(a[i]),float(b[i]));return false;
    }
    return true;
}
}
int main(int argc,char**){
    for(int pos:{1,64,128,129,2048,2051,2052,4096})
        for(int batch:{1,2,64})for(int m=1;m<=8;++m)for(int tail:{0,1}) {
            bool want=batch==1 && m<=4 && tail==0 && pos>128 && pos<=2051;
            if(sparse80::verify_window(batch,m,tail,pos)!=want)return 6;
        }
    for(uint64_t i:{0ull,1024ull,(1ull<<61)-1}) {
        if(sparse80::window_key(i,true)==sparse80::window_key(i,false))return 7;
        if(sparse80::window_key(i,true)==sparse80::window_key(i+1,false))return 8;
    }
    cudaStream_t s;check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Buffer<Row> rows(Max);
    Buffer<int> pages(Slots*4096),top(Max*512);
    Buffer<float> qkv(Max*9216),query(Max*4096),a(Words+256),b(Words+256);
    Buffer<BF> kv(Stride*(argc>1?Layers:1)),ref(Max*4096+32),got(Max*4096+32);
    for(size_t i=0;i<kv.n;i++)kv[i]=BF(sample(i+733)*2.f);
    for(size_t i=0;i<qkv.n;i++)qkv[i]=sample(i+151)*2.f;
    for(size_t i=0;i<query.n;i++)query[i]=sample(i+633)*3.f;
    for(int j=0;j<Slots;++j)for(int i=0;i<Pages;++i)pages[j*4096+i]=(i*7+4*j)%Pages;
    std::fill_n(top.p,top.n,0);
    auto run=[&](int m,int mode,int layer){
        auto k=kv.p+layer*Stride;
        if(!mode)sparse80::split_grouped(s,rows.p,pages.p,qkv.p,query.p,k,top.p,ref.p,m,a.p,4);
        else check_cuda(sparse80::short_verify(s,rows.p,pages.p,qkv.p,query.p,k,got.p,m,b.p));
        check_cuda(cudaGetLastError());
    };
    constexpr int modes=2;
    for(int m:{4,3,2,1}) {
        for(int mode=1;mode<modes;++mode){
            auto pair=[&]{run(m,0,0);run(m,mode,0);};
            Graph g=make_graph(s,pair);
            for(int count:{1,2,15,16,17,49,64,65,128,255,256,257,511,513,800,1023,1024,1025,1087,1152,2047,2048,2051}) {
                for(int j=0;j<m;++j)rows[j]={1,std::max(0,count-m+j),0,0,0,0,-1,0};
                std::fill_n(ref.p,ref.n,BF(-37));std::fill_n(got.p,got.n,BF(-37));
                std::fill_n(a.p,a.n,0.f);std::fill_n(b.p,b.n,0.f);
                if(count==128)pair();else check_cuda(cudaGraphLaunch(g,s));
                check_cuda(cudaStreamSynchronize(s));
                if(!exact(ref.p,got.p,got.n,"BF16")||!exact(a.p,b.p,m*16*4*258,"FP32 states")) {
                    std::fprintf(stderr,"m=%d count=%d mode=%d\n",m,count,mode);return 4;
                }
                for(size_t i=Words;i<b.n;++i)if(b[i]!=0.f)return 5;
            }
            check_cuda(cudaGraphExecDestroy(g));
        }
        std::printf("PASS attention m=%d %d variants x 23 contexts (1..2051)\n",m,modes-1);
    }
    if(argc==1)return 0;
    cudaEvent_t start,stop;check_cuda(cudaEventCreate(&start));check_cuda(cudaEventCreate(&stop));
    for(int m:{4,1})for(int count:{64,256,512,1024,1092,2048}) {
        for(int j=0;j<m;++j)rows[j]={2,count-m+j,0,0,0,0,-1,0};
        Graph g[modes];
        for(int mode=0;mode<modes;++mode)g[mode]=make_graph(s,[&]{
            for(int l=0;l<Layers;l++)run(m,mode,l);
        });
        constexpr int reps=12;
        for(int r=-2;r<8;r++)for(int y=0;y<modes;y++) {
            int mode=(r+y+2)%modes;
            check_cuda(cudaGraphLaunch(g[mode],s));check_cuda(cudaEventRecord(start,s));
            for(int j=0;j<reps;j++)check_cuda(cudaGraphLaunch(g[mode],s));
            check_cuda(cudaEventRecord(stop,s));check_cuda(cudaEventSynchronize(stop));
            float ms;check_cuda(cudaEventElapsedTime(&ms,start,stop));
            if(r>=0)std::printf("attn%d,%d,%d,%d,%.4f\n",m,count,r,mode,ms*1000/(Layers*reps));
        }
        for(auto x:g)check_cuda(cudaGraphExecDestroy(x));
    }
    check_cuda(cudaEventDestroy(start));check_cuda(cudaEventDestroy(stop));check_cuda(cudaStreamDestroy(s));
}
