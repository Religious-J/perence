// Require exact BF16 storage for all rows in supported prompt/verify bands.
// Replay a captured plan after the host has selected another shape.
#include "check.cuh"
#include "../kernels/h20_verify.cuh"
#include "../kernels/h20_prompt_gemm.cuh"

namespace {
using BF=__nv_bfloat16;
void check(cublasStatus_t result) {
    if(result!=CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr,"cuBLAS error %d\n",int(result));
        std::exit(2);
    }
}
__global__ void fill(BF *dest,int n,unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned z=(i+seed)*0x85ebca6bu;
    z=(z^(z>>16))*0xc2b2ae35u;
    float f=ldexpf((int(z>>16)-32768)*0x1p-19f,int(z%11)-5);
    dest[i]=BF(i%331 ? f : 0.f);
}
__global__ void compare(const BF *a,const BF *b,int n,int *first) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && (__bfloat16_as_ushort(a[i])!=__bfloat16_as_ushort(b[i]) || !isfinite(float(b[i]))))
        atomicMin(first,i);
}
}
int main() {
    cudaStream_t s;
    check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    cublasHandle_t h;
    check(cublasCreate(&h));
    check(cublasSetStream(h,s));
    constexpr int Max=4352,Guard=128;
    Buffer<char> scratch(32<<20);
    check(cublasSetWorkspace(h,scratch.p,scratch.n));
    int version,sms;
    check(cublasGetVersion(h,&version));
    check_cuda(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
    auto cfg=hopper::H20Verify::select(nullptr,sms,true,version);
    hopper::H20PromptGemm gemm;
    gemm.init(cfg);
    hopper::H20PromptGemm disabled;
    disabled.init(hopper::H20Verify::select("0",78,true,130101));
    for(int m:{1024,1052,1084,2048,2112,2176,2224,2304,3072,3216,4096,4348})
        if(disabled.plan(m,12288,2048) || gemm.plan(m,12288,4096) || gemm.plan(m,248320,2048))return 3;
    for(int m:{1,32,768,1023,1300,2047,2305,2560,3071,3329,4095,4353,5120})
        if(gemm.plan(m,12288,2048))return 4;
    for(int m:{3072,3168,3328,4096,4224,4352}) {
        for(int n:{12288,9216}) {
            if(gemm.plan(m,n,2048)!=cfg.split) {
                std::fprintf(stderr,"FAIL burst plan m=%d n=%d enabled=%d\n",m,n,int(cfg.split));
                return 10;
            }
        }
        if(gemm.plan(m,2048,4096))return 11;
    }
    Buffer<BF> input(Max*4096),weight(12288*2048),ref(Max*12288+Guard),out(Max*12288+Guard);
    Buffer<int> bad(1);
    for(int n:{12288,9216,2048}) {
        int k=n==2048?4096:2048,planned=0,cases=0;
        for(int seed:{77,5121}) {
            fill<<<Max*k/256,256,0,s>>>(input.p,Max*k,seed);
            fill<<<n*k/256,256,0,s>>>(weight.p,n*k,seed+19);
            for(int m=1024;m<=Max;m++) {
                if((m>1152 && m<2048) || (m>2304 && m<3072) || (m>3328 && m<4096))continue;
                if(m>2304 && n==2048)continue;
                bool use=gemm.plan(m,n,k);
                if(use)++planned;
                if(cfg.split && n==12288 && (m==2224 || m==2112) && !use)return 5;
                if(!cfg.split && use)return 6;
                int words=m*n+Guard;
                check_cuda(cudaMemsetAsync(ref.p+m*n,0,Guard*2,s));
                check_cuda(cudaMemsetAsync(out.p+m*n,0,Guard*2,s));
                check_cuda(cudaMemsetAsync(out.p,0xff,m*n*2,s));
                check_cuda(cudaMemsetAsync(bad.p,0x7f,4,s));
                check(hopper::prompt_project(h,input.p,weight.p,ref.p,m,n,k));
                auto launch=[&] {
                    check(gemm.run(h,s,scratch.p,input.p,weight.p,out.p,m,n,k));
                };
                if(m%16==0 || m==1052 || m==1084) {
                    cudaGraph_t graph;
                    cudaGraphExec_t exec;
                    check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
                    launch();
                    check_cuda(cudaStreamEndCapture(s,&graph));
                    check_cuda(cudaGraphInstantiate(&exec,graph,0));
                    check_cuda(cudaGraphDestroy(graph));
                    gemm.plan(m==2224?2112:2224,n,k);
                    check_cuda(cudaGraphLaunch(exec,s));
                    check_cuda(cudaGraphExecDestroy(exec));
                } else launch();
                compare<<<(words+255)/256,256,0,s>>>(ref.p,out.p,words,bad.p);
                int at;
                check_cuda(cudaMemcpyAsync(&at,bad.p,4,cudaMemcpyDeviceToHost,s));
                check_cuda(cudaStreamSynchronize(s));
                if(at<words) {
                    std::fprintf(stderr,"FAIL m=%d n=%d k=%d i=%d seed=%d\n",m,n,k,at,seed);
                    return 1;
                }
                ++cases;
            }
        }
        std::printf("PASS n=%d k=%d selected=%d total=%d\n",n,k,planned,cases);
    }
    check(cublasDestroy(h));
    check_cuda(cudaStreamDestroy(s));
}
