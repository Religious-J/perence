// Require identical FP32 partials and the same final BF16 rounding for the
// batched official projections, including DFlash2's packed output head.
#define PERENCE_HOPPER
#include "check.cuh"
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/hyper.cuh"
#include "../kernels/h20_verify.cuh"
#include "../kernels/batch_projection.cuh"
#include <cstring>

namespace {
__global__ void fill(BF *dst,int n,unsigned seed) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned x=i+seed;
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    float v=ldexpf((int(x>>16)-32768)*0x1p-15f,int(x%11)-5);
    dst[i]=BF(i%401?v:0.f);
}

__global__ void compare(const float *a,const float *b,int n,int *bad,bool round) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        float want=round?float(BF(a[i])):a[i];
        if(!isfinite(want) || __float_as_uint(want)!=__float_as_uint(b[i]))atomicMin(bad,i);
    }
}
}

int main() {
    auto policy=hopper::H20Verify::select(nullptr,78,true,130101);
    for(bool enabled:{false,true}) for(bool official:{false,true}) {
        auto config=hopper::H20Verify::select(enabled?"1":"0",78,official,130101,!official);
        for(int m:{1,4,5,8,9,12,16,17,24,31,32,33,64}) for(int n:{640,2048,9216,12288,12352,248320}) {
            bool want=enabled && official && m>=5 && m<=32 && (n==9216 || n==12288 || n==248320);
            if(config.batch_projection(m,n,2048)!=want || config.batch_projection(m,n,4096))return 2;
        }
    }
    if(hopper::H20Verify::select(nullptr,132,true,130101).batch_projection(32,12288,2048))return 3;
    cudaStream_t s;
    check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    constexpr int N=248320,Guard=128;
    Buffer<BF> src(32*2048),weight(size_t(N)*2048);
    Buffer<float> ref(N*32+Guard),out(N*32+Guard);
    Buffer<int> bad(1);
    for(int n:{9216,12288,N}) {
        fill<<<n*8,256,0,s>>>(weight.p,n*2048,n+617);
        for(int m=5;m<=32;m++) for(bool round:{false,true}) {
            if(!policy.batch_projection(m,n,2048))return 4;
            const int words=m*n+Guard;
            check_cuda(cudaMemsetAsync(ref.p,0,words*sizeof(float),s));
            check_cuda(cudaMemsetAsync(out.p,0,words*sizeof(float),s));
            check_cuda(cudaMemsetAsync(bad.p,0x7f,sizeof(int),s));
            cudaGraph_t g;
            cudaGraphExec_t replay;
            check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            if(round) hopper::batch_project<true>(s,src.p,weight.p,out.p,m,n);
            else hopper::batch_project<false>(s,src.p,weight.p,out.p,m,n);
            check_cuda(cudaStreamEndCapture(s,&g));
            check_cuda(cudaGraphInstantiate(&replay,g,0));
            check_cuda(cudaGraphDestroy(g));
            for(int i=0;i<2;i++) {
                fill<<<m*8,256,0,s>>>(src.p,m*2048,m+7+91*i);
                hc80::run<2048,8>(s,src.p,weight.p,ref.p,m,n);
                check_cuda(cudaMemsetAsync(out.p,0xff,m*n*sizeof(float),s));
                check_cuda(cudaGraphLaunch(replay,s));
                compare<<<(words+255)/256,256,0,s>>>(ref.p,out.p,words,bad.p,round);
            }
            check_cuda(cudaStreamSynchronize(s));
            check_cuda(cudaGraphExecDestroy(replay));
            if(bad[0]<words) {
                int i=bad[0];
                std::fprintf(stderr,"FAIL m=%d n=%d i=%d %a vs %a\n",m,n,i,ref[i],out[i]);
                return 1;
            }
            std::printf("PASS m=%d n=%d rounded=%d graph replay and guard\n",m,n,round);
        }
    }
    check_cuda(cudaStreamDestroy(s));
}
