// Sparse single-client QSA: the exact selected-group order and 32-way
// partition reduction must survive the K/V split, including the last 1..3 keys.
#include "check.cuh"
#include "../../perence-a100/kernels/attention.cuh"
#include "../kernels/short_verify.cuh"
#include "../kernels/history.cuh"
#include <random>
#include <numeric>
#include <cstring>

namespace sparse80 {
template<class Cache>
__global__ void pack_indexed(const Row *rows,const int *pages,const float *qkv,
                             const BF *qn,const BF *kn,float *query,Cache cache) {
    write_qkv<true>(rows,pages,qkv,qn,kn,query,cache);
}
}

namespace {
constexpr int Pages=67,Stride=Pages*256*1024;
constexpr int Max=4,Words=Max*196608,Parts=32;
template<class Out,bool Bytes>
void test(cudaStream_t s,bool timed) {
    using Cell=std::conditional_t<Bytes,int8_t,BF>;
    Buffer<Cell> cache(Stride);
    Buffer<float> scales(Stride/256);
    Buffer<int> pages(2*4096),top(Max*512);
    Buffer<Row> rows(Max);
    Buffer<float> qkv(Max*9216),query(Max*4096),packed(Max*4096);
    Buffer<BF> qn(256),kn(256),iqn(128),ikn(128);
    Buffer<BF> raw(Stride/1024*raw_width),raw2(raw.n),keys(Stride/1024*32),keys2(keys.n);
    Buffer<float> ix(Max*640),ix2(Max*640),workspace(2<<20);
    Buffer<int> picks(Max*512),picks2(Max*512);
    std::fill_n(raw.p,raw.n,BF(0));std::fill_n(raw2.p,raw.n,BF(0));
    for(size_t i=0;i<keys.n;i++)keys[i]=keys2[i]=BF(sample(i+907));
    for(int i=0;i<128;i++){iqn[i]=BF(sample(i));ikn[i]=BF(sample(i+430));}
    Buffer<Out> ref(Max*4096+64),got(Max*4096+64);
    Buffer<float> a(Words+64),b(Words+64);
    for(int i=0;i<Pages;i++) pages[4096+i]=(i*13+5)%Pages;
    for(int i=0;i<256;i++){qn[i]=BF(sample(i+733));kn[i]=BF(sample(i+145));}
    std::mt19937 rng(487);
    for(int i=0;i<Stride;i++) {
        auto x=rng();
        if constexpr(Bytes) cache[i]=static_cast<int8_t>((x&128)|(x%127));
        else cache[i]=BF(float(int(x>>16)-32768)/16384.f);
    }
    for(size_t i=0;i<scales.n;i++)scales[i]=(1+rng()%31)*.00025f;
    auto kv=[&] {
        if constexpr(Bytes)return hopper::History{cache.p,scales.p};
        else return cache.p;
    }();
    cudaEvent_t start,stop;
    check_cuda(cudaEventCreate(&start));check_cuda(cudaEventCreate(&stop));
    for(int m:{1,2,3,4}) {
        constexpr int Modes=5;
        cudaGraphExec_t graph[Modes];
        auto dispatch=[&](int mode){
            if(!mode) {
                qkv_store<<<dim3(18,m),128,0,s>>>(rows.p,pages.p,qkv.p,qn.p,kn.p,query.p,kv);
                sparse80::split_grouped(s,rows.p,pages.p,qkv.p,query.p,kv,top.p,ref.p,m,a.p,Parts);
            } else {
                sparse80::pack_indexed<<<dim3(18,m),128,0,s>>>(rows.p,pages.p,qkv.p,qn.p,kn.p,packed.p,kv);
                auto run=[&](auto width) {
                    check_cuda(sparse80::indexed_verify<decltype(width)::value>(s,rows.p,pages.p,qkv.p,
                                    packed.p,kv,top.p,got.p,m,b.p));
                };
                switch(mode) {
                    case 1:run(std::integral_constant<int,1>());break;
                    case 2:run(std::integral_constant<int,2>());break;
                    case 3:run(std::integral_constant<int,4>());break;
                    case 4:run(std::integral_constant<int,8>());break;
                }
            }
        };
        for(int v=0;v<Modes;v++) {
            cudaGraph_t g;
            check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            dispatch(v);
            check_cuda(cudaStreamEndCapture(s,&g));
            check_cuda(cudaGraphInstantiate(&graph[v],g,0));
            check_cuda(cudaGraphDestroy(g));
        }
        for(int count:{2055,2056,2057,2058,2059,2305,3073,4096,8193,16383}) {
            for(int i=0;i<m;i++){
                int n=count-m+i+1;
                rows[i]={1,n-1,n+7,0,0,0,-1,12345};
                std::vector<int> ids(n/4);
                std::iota(ids.begin(),ids.end(),0);
                std::shuffle(ids.begin(),ids.end(),rng);
                std::copy_n(ids.begin(),512,top.p+i*512);
            }
            for(int j=0;j<m*9216;j++)qkv[j]=sample(j+count*23)*2.f;
            for(size_t i=0;i<ix.n;i++)ix[i]=ix2[i]=sample(i+count);
            int stride=1024;
            while(stride<count/4)stride*=2;
            // Reference store + selection and fused store + selection.
            qkv_store<<<dim3(18,m),128,0,s>>>(rows.p,pages.p,qkv.p,qn.p,kn.p,query.p,kv);
            launch_index(s,rows.p,pages.p,ix.p,iqn.p,ikn.p,raw.p,keys.p,m,m,stride,
                         workspace.p,picks.p);
            sparse80::save_indexed<<<dim3(23,m),128,0,s>>>(rows.p,pages.p,qkv.p,qn.p,kn.p,
                              packed.p,kv,ix2.p,iqn.p,ikn.p,raw2.p,keys2.p,m);
            select_index(s,rows.p,pages.p,ix2.p,keys2.p,m,m,stride,workspace.p,picks2.p);
            check_cuda(cudaStreamSynchronize(s));
            if(std::memcmp(raw.p,raw2.p,raw.n*sizeof(BF)) || std::memcmp(keys.p,keys2.p,keys.n*sizeof(BF))
                 || std::memcmp(ix.p,ix2.p,ix.n*sizeof(float)) || std::memcmp(picks.p,picks2.p,m*512*sizeof(int)))
                std::exit(8);
            std::fill_n(ref.p,ref.n,Out(-37));
            check_cuda(cudaGraphLaunch(graph[0],s));check_cuda(cudaStreamSynchronize(s));
            for(int v=1;v<Modes;v++){
                std::fill_n(got.p,got.n,Out(-37));
                std::fill_n(b.p,b.n,-91.f);
                if(count==2055)dispatch(v);
                else check_cuda(cudaGraphLaunch(graph[v],s));
                check_cuda(cudaStreamSynchronize(s));
                size_t words=m*16*Parts*258;
                if(std::memcmp(ref.p,got.p,got.n*sizeof(Out)) || std::memcmp(a.p,b.p,words*sizeof(float))) {
                    size_t pos=0;
                    while(pos<words && a[pos]==b[pos])pos++;
                    std::fprintf(stderr,"sparse mismatch kv=%zu out=%zu n=%d m=%d v=%d at=%zu (%a,%a)\n",
                                 sizeof(Cell),sizeof(Out),count,m,v,pos,a[pos],b[pos]);
                    std::exit(3);
                }
                for(int i=0;i<m*4096;i++)if(!std::isfinite(float(got[i])))std::exit(4);
                for(size_t i=m*196608;i<b.n;i++) if(b[i]!=-91.f)std::exit(5);
            }
            if(timed && sizeof(Out)==4 && (m==1 || m==4) && (count==3073||count==8193)) {
                float ms[Modes][9];
                for(int r=-1;r<9;r++)for(int j=0;j<Modes;j++){
                    int id=(r+1+j)%Modes;
                    check_cuda(cudaEventRecord(start,s));
                    for(int k=0;k<24;k++)check_cuda(cudaGraphLaunch(graph[id],s));
                    check_cuda(cudaEventRecord(stop,s));check_cuda(cudaEventSynchronize(stop));
                    if(r>=0)check_cuda(cudaEventElapsedTime(ms[id]+r,start,stop));
                }
                std::printf("kv=%zu m=%d n=%d us",sizeof(Cell),m,count);
                for(auto &z:ms){std::sort(z,z+9);std::printf(" %.2f",z[4]*1000/24);}
                std::puts("");
            }
        }
        for(auto g:graph)check_cuda(cudaGraphExecDestroy(g));
    }
    check_cuda(cudaEventDestroy(start));check_cuda(cudaEventDestroy(stop));
    std::printf("PASS selected attention KV=%zu out=%zu m=1..4 exact FP32 states and projection inputs\n",
                 sizeof(Cell),sizeof(Out));
}
}
int main(int argc,char**) {
    for(int batch:{1,2,64})for(int len=1;len<=8;len++)for(int tail:{0,1})
        for(int hi:{2048,2051,2052,2053,2054,2055,4096,262144}) {
            bool want=batch==1 && len<=4 && !tail && hi-len>=2051;
            if(sparse80::indexed_window(batch,len,tail,hi)!=want)return 10;
        }
    cudaStream_t s;check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    test<float,false>(s,argc>1);
    test<float,true>(s,argc>1);
    test<BF,false>(s,false);
    test<BF,true>(s,false);
    check_cuda(cudaStreamDestroy(s));
}
