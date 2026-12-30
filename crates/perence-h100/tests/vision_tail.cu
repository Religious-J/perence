// Standalone correctness and timing check. No model, image files, or server required.
#define PERENCE_HOPPER
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/vision.cuh"
#include <array>
#include <cstdio>
#include <random>

namespace {
constexpr int guard_words=128;
constexpr int variants=2;

void launch(Device &d,const BF *x,BF *y,int t,int n,int variant) {
    const dim3 grid(16,(n+63)/64,t);
    using a100_vision::attend_tiles;
    switch(variant) {
        case 0: attend_tiles<false><<<grid,128,0,d.stream>>>(x,y,n); break;
        case 1: attend_tiles<true><<<grid,128,0,d.stream>>>(x,y,n); break;
        default: a100_vision::attention(d,x,y,t,n);
    }
    check(cudaGetLastError());
}

void validate(Device &d,const BF *x,BF *dst,int t,int n) {
    const int words=t*n*1152;
    std::vector<uint16_t> reference(words+2*guard_words),got(reference.size());
    const size_t bytes=got.size()*sizeof(uint16_t);
    for(int variant=0;variant<=variants;variant++) {
        check(cudaMemsetAsync(dst,0xa5,bytes,d.stream));
        check(cudaMemsetAsync(dst+guard_words,variant?0x55:0xff,words*sizeof(BF),d.stream));
        launch(d,x,dst+guard_words,t,n,variant);
        check(cudaMemcpyAsync(got.data(),dst,bytes,cudaMemcpyDeviceToHost,d.stream));
        check(cudaStreamSynchronize(d.stream));
        if(!variant) reference=got;
        for(int i=0;i<int(got.size());i++) {
            bool guard=i<guard_words || i>=words+guard_words;
            if(guard ? got[i]!=0xa5a5 : (got[i]!=reference[i] || (got[i]&0x7f80)==0x7f80)) {
                std::fprintf(stderr,"t=%d n=%d variant=%d word=%d guard=%d ref=%04x got=%04x\n",
                             t,n,variant,i-guard_words,int(guard),reference[i],got[i]);
                throw std::runtime_error("vision attention differs from the original kernel");
            }
        }
    }
}

void time_variants(Device &d,const BF *x,BF *dst,int n) {
    constexpr int samples=21, repeats=8;
    std::array<std::array<float,samples>,variants> elapsed{};
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for(int i=0;i<variants*3;i++) launch(d,x,dst,1,n,i%variants);
    check(cudaStreamSynchronize(d.stream));
    for(int sample=0;sample<samples;sample++) {
        for(int i=0;i<variants;i++) {
            int variant=(i+sample)%variants;
            check(cudaEventRecord(start,d.stream));
            for(int j=0;j<repeats;j++) launch(d,x,dst,1,n,variant);
            check(cudaEventRecord(stop,d.stream));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms,start,stop));
            elapsed[variant][sample]=ms*1000/repeats;
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    for(auto &series:elapsed) std::sort(series.begin(),series.end());
    const int mid=samples/2;
    std::printf("{\"patches\":%d,\"samples\":%d,\"repeats\":%d,"
                "\"baseline_p50_us\":%.3f,"
                "\"tail64_p50_us\":%.3f,"
                "\"baseline_p95_us\":%.3f,\"tail64_p95_us\":%.3f}\n",
                n,samples,repeats,elapsed[0][mid],elapsed[1][mid],
                elapsed[0][19],elapsed[1][19]);
    std::fflush(stdout);
}
}

int main(int argc,char **argv) {
    bool correctness_only=argc==2 && std::strcmp(argv[1],"--check")==0;
    if(argc!=1 && !correctness_only) return 2;
    Device d;
    check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    constexpr int capacity=a100_vision::max_patches;
    auto *x=d.alloc<BF>(capacity*3456);
    auto *dst=d.alloc<BF>(capacity*1152+2*guard_words);
    std::vector<BF> inputs(capacity*3456);
    std::mt19937 rng(64072);
    std::normal_distribution<float> draw;
    for(size_t i=0;i<inputs.size();i++) inputs[i]=draw(rng)*(i%37==0?4.f:1.f);
    check(cudaMemcpy(x,inputs.data(),inputs.size()*sizeof(BF),cudaMemcpyHostToDevice));
    // Include one/partial tiles, full and ragged ring wraps, and multi-frame offsets.
    for(int n:{4,28,32,36,64,68,96,100,124,128,132,324,2048,2052,3520,3888,3996,4056,4096})
        validate(d,x,dst,1,n);
    validate(d,x,dst,2,84);
    validate(d,x,dst,3,512);
    validate(d,x,dst,4,484);
    std::puts("{\"exact_bf16_and_guards\":true,\"shapes\":22}");
    if(!correctness_only)
        for(int n:{3520,3888,3996,4056,4096}) time_variants(d,x,dst+guard_words,n);
}
