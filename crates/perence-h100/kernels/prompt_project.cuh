#pragma once
#include <cublas_v2.h>
#include <cuda_bf16.h>
namespace hopper {
// Match the FP32 GEMM accumulator and BF16 storage boundary of Device::linear.
inline cublasStatus_t prompt_project(cublasHandle_t handle,const __nv_bfloat16 *x,const __nv_bfloat16 *w,
                                    __nv_bfloat16 *y,int m,int n,int k) {
    const float a=1.f,b=0.f;
    return cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&a,w,CUDA_R_16BF,k,
                        x,CUDA_R_16BF,k,&b,y,CUDA_R_16BF,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
}
