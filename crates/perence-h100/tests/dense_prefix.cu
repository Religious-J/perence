#include "check.cuh"
#include "../kernels/history.cuh"
#include "../../perence-a100/kernels/attention.cuh"
#include "../kernels/dense_prefix.cuh"
#include <cstring>

int main() {
    constexpr int n=8192;
    Buffer<int> pages(4096),top(n*512);
    Buffer<Row> rows(n);
    Buffer<float> qkv(n*9216),query(n*4096),scales(n*4),reference(n*4096),actual(n*4096);
    Buffer<int8_t> data(n*1024);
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
    for(int m:{2052,2053,2112,2138,2191,2264,2277,2343,2344,2345,2377,2422,2514,
               2587,2655,2656,2657,2886,3072,3171,3924,4032,4096,4097,4791,5909,6144,7759,8192}) {
        int stride=m/4<=1024?1024:2048;
        auto baseline=[&]{
            // Above 2048 this path always dispatches the single-warp kernel.
            launch_attention(stream,rows.p,pages.p,qkv.p,query.p,cache,top.p,reference.p,
                             m,m,stride,nullptr);
        };
        auto candidate=[&]{
            hopper::prefix_attention(stream,rows.p,pages.p,qkv.p,query.p,cache,top.p,actual.p,m);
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
        baseline();
        candidate();
        check_cuda(cudaStreamSynchronize(stream));
        float original=measure(baseline),mixed=measure(candidate);
        for(int i=0;i<m*4096;i++) {
            if(!std::isfinite(reference[i]) || std::memcmp(reference.p+i,actual.p+i,sizeof(float))) {
                std::fprintf(stderr,"m=%d row=%d col=%d ref=%.9g got=%.9g\n",
                             m,i/4096,i%4096,reference[i],actual[i]);
                return 1;
            }
        }
        std::printf("attention rows=%d changed=0 old_us=%.3f new_us=%.3f saved_us=%.3f\n",
                    m,original,mixed,original-mixed);
        std::fflush(stdout);
    }
    check_cuda(cudaEventDestroy(start));
    check_cuda(cudaEventDestroy(end));
    check_cuda(cudaStreamDestroy(stream));
    std::puts("PASS dense-prefix parity at 29 shapes, scrambled pages and FP8 KV");
}
