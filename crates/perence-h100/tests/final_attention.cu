#include "check.cuh"
#include "../kernels/history.cuh"
#include "../../perence-a100/kernels/attention.cuh"
#include "../kernels/final_attention.cuh"
#include <cstring>

int main() {
    constexpr int n=8192;
    Buffer<int> pages(4096),top(n*512);
    Buffer<Row> rows(n);
    Buffer<float> qkv(n*9216),query(n*4096),scales(n*4),reference(n*4096),actual(n*4096);
    Buffer<int8_t> data(n*1024);
    Buffer<float> scratch(4*1024*1024);
    Buffer<BF> norm(256);
    for(int j=0;j<n/256;j++) pages[j]=(j*7+11)%(n/256);
    for(int i=0;i<n;i++) {
        rows[i]={0,i,i,0,0,0,-1,0};
        const int span=std::max(1,(i+1)/2048);
        for(int j=0;j<512;j++) top[i*512+j]=j*span+mix_bits(i*1339+j)%span;
    }
    for(int i=0;i<256;i++) norm[i]=BF(.5f*sample(i));
    for(size_t i=0;i<qkv.n;i++) qkv[i]=sample(i+37);
    hopper::History cache{data.p,scales.p};
    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    qkv_store<<<dim3(18,n),128,0,stream>>>(rows.p,pages.p,qkv.p,norm.p,norm.p,query.p,cache);
    check_cuda(cudaStreamSynchronize(stream));
    cudaEvent_t start,end;
    check_cuda(cudaEventCreate(&start));
    check_cuda(cudaEventCreate(&end));
    for(auto span:std::vector<std::pair<int,int>>{{0,97},{0,128},{0,256},{0,1024},
                {0,1025},{0,1026},{0,1027},{0,1028},{0,2011},{0,2048},{0,2051},{0,2052},
                {0,2377},{0,2587},{0,4032},{0,4096},{0,8192},{2134,241},{4096,1024}}) {
        int offset=span.first,m=span.second,stride=512;
        while(stride<(offset+m)/4) stride*=2;
        auto r=rows.p+offset;
        auto x=qkv.p+offset*9216;
        auto q=query.p+offset*4096;
        auto t=top.p+offset*512;
        auto baseline=[&]{
            if(stride<=512 && m<=1024)
                sparse80::short_attention(stream,r,pages.p,x,q,cache,t,reference.p,m,scratch.p);
            else
                launch_attention(stream,r,pages.p,x,q,cache,t,reference.p,m,m,stride,scratch.p);
        };
        const int keep=hopper::final_queries(m,stride,m-1);
        if(keep<1 || keep>4) return 2;
        auto candidate=[&]{
            check_cuda(hopper::final_attention(stream,r,pages.p,x,q,cache,t,actual.p,m,
                                               stride,keep,scratch.p));
        };
        auto measure=[&](auto call) {
            constexpr int repeats=5;
            call();
            check_cuda(cudaEventRecord(start,stream));
            for(int i=0;i<repeats;i++) call();
            check_cuda(cudaEventRecord(end,stream));
            check_cuda(cudaEventSynchronize(end));
            float ms=0;
            check_cuda(cudaEventElapsedTime(&ms,start,end));
            return ms*1000.f/repeats;
        };
        check_cuda(cudaMemsetAsync(actual.p,0xff,m*4096*sizeof(float),stream));
        baseline();
        candidate();
        check_cuda(cudaStreamSynchronize(stream));
        float original=measure(baseline),tail=measure(candidate);
        for(int i=0;i<m*4096;i++) {
            float want=i<(m-keep)*4096 ? 0.f : reference[i];
            if(!std::isfinite(want) || std::memcmp(&want,actual.p+i,sizeof(float))) {
                std::fprintf(stderr,"m=%d offset=%d row=%d col=%d ref=%.9g got=%.9g\n",
                             m,offset,i/4096,i%4096,want,actual[i]);
                return 1;
            }
        }
        std::printf("rows=%d offset=%d keep=%d old_us=%.3f new_us=%.3f saved_us=%.3f\n",
                    m,offset,keep,original,tail,original-tail);
        std::fflush(stdout);
    }
    check_cuda(cudaEventDestroy(start));
    check_cuda(cudaEventDestroy(end));
    check_cuda(cudaStreamDestroy(stream));
    std::puts("PASS final attention parity at 19 shapes, scrambled pages and FP8 KV");
}
