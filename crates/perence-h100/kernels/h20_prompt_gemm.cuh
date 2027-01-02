#pragma once
#include "h20_verify.cuh"
#include "prompt_project.cuh"
#include <cublasLt.h>

namespace hopper {

// The prompt/verify boundary shifts by a few rows as requests finish.
// Use the 78-SM tile choices only on the cuBLAS release validated against
// the original GEMM. Other shapes and unsupported plans use prompt_project.
class H20PromptGemm {
#if CUBLAS_VERSION >= 130101
    struct Tile {
        cublasLtMatmulTile_t shape;
        uint16_t cluster;
        unsigned option;
    };
    static Tile tile(int m,int n) {
        constexpr uint16_t one=CUBLASLT_CLUSTER_SHAPE_1x1x1;
        constexpr uint16_t wide=CUBLASLT_CLUSTER_SHAPE_2x1x1;
        // M = prompt rows + verifier rows. Values are cuBLASLt tile
        // dimensions in column-major order (features x token rows).
        if(m>=3072) {
            // Three or four full prompt spans with up to 256 verifier
            // rows. Only QKV benefits here. Keep the default output GEMM.
            if(n==12288) {
                if(m<4096)return {CUBLASLT_MATMUL_TILE_152x64,one,2};
                return {CUBLASLT_MATMUL_TILE_128x64,wide,2};
            }
            if(m<4096)return {CUBLASLT_MATMUL_TILE_128x80,wide,1};
            return {CUBLASLT_MATMUL_TILE_144x64,one,0};
        }
        if(n==12288) {
            if(m==1024)return {CUBLASLT_MATMUL_TILE_64x256,one,1};
            if(m<=1056)return {CUBLASLT_MATMUL_TILE_64x176,wide,3};
            if(m<=1088)return {CUBLASLT_MATMUL_TILE_224x64,one,2};
            if(m==2048)return {CUBLASLT_MATMUL_TILE_176x64,wide,2};
            if(m<=2080)return {CUBLASLT_MATMUL_TILE_128x160,wide,1};
            if(m<=2112)return {CUBLASLT_MATMUL_TILE_128x64,wide,2};
            if(m<=2176)return {CUBLASLT_MATMUL_TILE_224x64,one,2};
            if(m<=2240)return {CUBLASLT_MATMUL_TILE_48x320,one,2};
            if(m<=2280)return {CUBLASLT_MATMUL_TILE_64x152,one,1};
            return {CUBLASLT_MATMUL_TILE_184x64,one,2};
        }
        if(n==9216) {
            if(m==1024 || m==2048 || (m>2080 && m<=2112))return {CUBLASLT_MATMUL_TILE_136x64,one,2};
            if(m<=1040)return {CUBLASLT_MATMUL_TILE_128x80,wide,1};
            if(m<=1056)return {CUBLASLT_MATMUL_TILE_64x152,wide,3};
            if(m<=1088 || m>2280)return {CUBLASLT_MATMUL_TILE_144x64,one,0};
            if(m>2112 && m<=2176)return {CUBLASLT_MATMUL_TILE_168x64,one,2};
            if(m>2240)return {CUBLASLT_MATMUL_TILE_64x176,one,3};
            return {CUBLASLT_MATMUL_TILE_64x160,one,3};
        }
        if(m==1024 || m==2048)return {CUBLASLT_MATMUL_TILE_72x128,one,2};
        if(m<=1056)return {CUBLASLT_MATMUL_TILE_256x56,wide,3};
        if(m<=1088)return {CUBLASLT_MATMUL_TILE_232x64,one,2};
        if(m<=2112)return {CUBLASLT_MATMUL_TILE_64x176,wide,3};
        if(m<=2176)return {CUBLASLT_MATMUL_TILE_64x128,one,1};
        return {CUBLASLT_MATMUL_TILE_64x136,one,3};
    }

    struct Plan {
        int rows=0;
        bool ready=false;
        cublasLtMatrixLayoutOpaque_t weights{},inputs{},outputs{};
        cublasLtMatmulAlgo_t algo{};
    };
    // Each of these three shapes is shared across all layers of a forward
    // pass. Keep one entry per shape, independent of the graph cache.
    Plan plans[3];
    cublasLtHandle_t lt{};
    cublasLtMatmulDescOpaque_t mat{};
    static constexpr size_t bytes=256;
    static int index(int n) {return n==12288?0:n==9216?1:2;}
    bool configure(Plan &p,int m,int n,int k) {
        const auto t=tile(m,n);
        auto set=[&](cublasLtMatmulAlgoConfigAttributes_t key,auto value) {
            return cublasLtMatmulAlgoConfigSetAttribute(&p.algo,key,&value,sizeof(value))==CUBLAS_STATUS_SUCCESS;
        };
        // Algorithm 66, unsplit K. Only tile geometry and rasterization
        // vary. The BF16 storage and FP32 accumulator never change.
        cublasLtMatmulHeuristicResult_t result{};
        return cublasLtMatrixLayoutInit(&p.weights,CUDA_R_16BF,k,n,k)==CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutInit(&p.inputs,CUDA_R_16BF,k,m,k)==CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutInit(&p.outputs,CUDA_R_16BF,n,m,n)==CUBLAS_STATUS_SUCCESS &&
               cublasLtMatmulAlgoInit(lt,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16BF,CUDA_R_16BF,
                                      CUDA_R_16BF,CUDA_R_16BF,66,&p.algo)==CUBLAS_STATUS_SUCCESS &&
               set(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,t.cluster) &&
               set(CUBLASLT_ALGO_CONFIG_TILE_ID,t.shape) &&
               set(CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_MATMUL_STAGES_64xAUTO) &&
               set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,t.option) &&
               set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM,1) &&
               cublasLtMatmulAlgoCheck(lt,&mat,&p.weights,&p.inputs,&p.outputs,&p.outputs,
                                        &p.algo,&result)==CUBLAS_STATUS_SUCCESS &&
               result.state==CUBLAS_STATUS_SUCCESS && result.workspaceSize<=bytes;
    }
#endif
public:
    H20PromptGemm()=default;
    H20PromptGemm(const H20PromptGemm&)=delete;
    H20PromptGemm &operator=(const H20PromptGemm&)=delete;
    ~H20PromptGemm() {
#if CUBLAS_VERSION >= 130101
        if(lt)cublasLtDestroy(lt);
#endif
    }
    void init(const H20Verify &cfg) {
#if CUBLAS_VERSION >= 130101
        const auto tr=CUBLAS_OP_T;
        if(cfg.split && cublasLtGetVersion()==130101 && !lt &&
           cublasLtMatmulDescInit(&mat,CUBLAS_COMPUTE_32F,CUDA_R_32F)==CUBLAS_STATUS_SUCCESS &&
           cublasLtMatmulDescSetAttribute(&mat,CUBLASLT_MATMUL_DESC_TRANSA,&tr,sizeof(tr))==CUBLAS_STATUS_SUCCESS) {
            cublasLtHandle_t h{};
            if(cublasLtCreate(&h)==CUBLAS_STATUS_SUCCESS)lt=h;
        }
#endif
    }
    bool plan(int m,int n,int k) {
#if CUBLAS_VERSION >= 130101
        const bool burst=(n==12288 || n==9216) &&
                         ((m>=3072 && m<=3328) || (m>=4096 && m<=4352));
        if(!lt || !((m>=1024 && m<=1088) || (m>=2048 && m<=2304) || burst))return false;
        if(!((k==2048 && (n==12288 || n==9216)) || (k==4096 && n==2048)))return false;
        auto &p=plans[index(n)];
        if(p.rows!=m) {
            p.rows=m;
            p.ready=configure(p,m,n,k);
        }
        return p.ready;
#else
        return false;
#endif
    }
    cublasStatus_t run(cublasHandle_t handle,cudaStream_t stream,void *scratch,const __nv_bfloat16 *x,
                       const __nv_bfloat16 *w,__nv_bfloat16 *out,int m,int n,int k) {
#if CUBLAS_VERSION >= 130101
        if(scratch && plan(m,n,k)) {
            auto &p=plans[index(n)];
            const float alpha=1.f,beta=0.f;
            auto status=cublasLtMatmul(lt,&mat,&alpha,w,&p.weights,x,&p.inputs,&beta,out,&p.outputs,
                                        out,&p.outputs,&p.algo,scratch,bytes,stream);
            if(status!=CUBLAS_STATUS_NOT_SUPPORTED)return status;
            p.ready=false;
        }
#endif
        return prompt_project(handle,x,w,out,m,n,k);
    }
};
}
