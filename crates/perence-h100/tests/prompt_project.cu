// The official QKV projections round the FP32 accumulator once, to BF16.
#include "check.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <stdexcept>
using BF=__nv_bfloat16;
static void check(cublasStatus_t x) {
    if(x!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(x));
}
#include "../kernels/prompt_project.cuh"
#include "../kernels/h20_verify.cuh"

template<class T> T* alloc(int n) {
    T *p=nullptr;check_cuda(cudaMalloc(&p,n*sizeof(T)));return p;
}
__global__ void init(BF *p,int n,unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned t=(unsigned(i)+seed);
    t=((t>>16)^t)*0x45d9f3bu;t=((t>>16)^t)*0x45d9f3bu;t=(t>>16)^t;
    float f=(int(t>>16)-32768)*0x1p-20f;
    p[i]=BF((seed&1)?ldexpf(f,int(t%9)-4):f);
}
__global__ void compare(const float *a,const BF *b,int n,int *err) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && __bfloat16_as_ushort(BF(a[i]))!=__bfloat16_as_ushort(b[i])) atomicAdd(err,1);
}
__global__ void round_old(float *a,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)a[i]=float(BF(a[i]));
}
int main(int argc,char **) {
    cudaStream_t s;check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    cublasHandle_t h;check(cublasCreate(&h));check(cublasSetStream(h,s));
    auto scratch=alloc<char>(32<<20);check(cublasSetWorkspace(h,scratch,32<<20));
    int version;check(cublasGetVersion(h,&version));std::printf("cuBLAS %d\n",version);
    constexpr int Max=2560;
    auto x=alloc<BF>(Max*4096),w=alloc<BF>(12288*2048),out=alloc<BF>(Max*12288);
    auto y=alloc<float>(Max*12288);auto err=alloc<int>(1);
    cudaEvent_t t0,t1;check_cuda(cudaEventCreate(&t0));check_cuda(cudaEventCreate(&t1));
    int total=0;
    for(int n:{12288,9216,2048}) {
        int k=n==2048?4096:2048;
        int bad=0,cases=0;
        for(int seed:{121,172,351,470}) {
            init<<<Max*k/256,256,0,s>>>(x,Max*k,seed);
            init<<<n*k/256,256,0,s>>>(w,n*k,seed+23208);
            for(int m=33;m<=Max;m+=m<256?1:(m<1024?16:1)) {
                if(m<256 && !hopper::H20Verify::wide_rows(m))return 3;
                auto old=[&] {
                    const float a=1.f,b=0.f;
                    check(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&a,w,CUDA_R_16BF,k,
                        x,CUDA_R_16BF,k,&b,y,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                };
                auto fast=[&] {check(hopper::prompt_project(h,x,w,out,m,n,k));};
                old();fast();
                check_cuda(cudaMemsetAsync(err,0,sizeof(int),s));
                compare<<<m*n/256,256,0,s>>>(y,out,m*n,err);
                int wrong;
                check_cuda(cudaMemcpyAsync(&wrong,err,sizeof(int),cudaMemcpyDeviceToHost,s));
                check_cuda(cudaStreamSynchronize(s));++cases;
                if(wrong) {if(bad<10||m==1024)std::printf("FAIL m=%d n=%d seed=%d different=%d/%d\n",m,n,seed,wrong,m*n);++bad;}
                if(argc>1 && seed==121 && !(m%256)) {
                    auto time=[&](auto fn) {
                        check_cuda(cudaEventRecord(t0,s));for(int j=0;j<24;++j)fn();check_cuda(cudaEventRecord(t1,s));
                        check_cuda(cudaEventSynchronize(t1));float ms; check_cuda(cudaEventElapsedTime(&ms,t0,t1));
                        return ms*1000.f/24.f;
                    };
                    auto ref=time(old);
                    auto prev=time([&]{old();round_old<<<m*n/256,256,0,s>>>(y,m*n);});
                    auto next=time(fast);
                    std::printf("m=%d n=%d gemm %.2f plus rounding %.2f BF16 %.2f us\n",m,n,ref,prev,next);
                }
            }
        }
        std::printf("n=%d k=%d passed %d/%d\n",n,k,cases-bad,cases);total+=bad;
    }
    check_cuda(cudaEventDestroy(t0));check_cuda(cudaEventDestroy(t1));
    check(cublasDestroy(h));check_cuda(cudaStreamDestroy(s));
    for(void *p:std::vector<void*>{scratch,x,w,out,y,err})check_cuda(cudaFree(p));
    return total?2:0;
}
