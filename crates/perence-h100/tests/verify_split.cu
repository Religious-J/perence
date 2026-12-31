// Regression for [half][row][channel] projection results fused into residual norm.
#include "check.cuh"
#include "../kernels/engine.cu"
#include <cstring>

int main() {
    Engine d;
    check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    check(cublasCreate(&d.handle));check(cublasSetStream(d.handle,d.stream));
    check(cublasSetWorkspace(d.handle,d.alloc<uint8_t>(32<<20),32<<20));
    constexpr int k=4096,n=2048;
    Buffer<BF> w(n*k),x(4*k),norm(8192);
    for(size_t i=0;i<w.n;++i) w[i]=BF(sample(13*i+7)*.025f);
    for(size_t i=0;i<norm.n;++i) norm[i]=BF(sample(23*i+5)*.125f);
    for(int m:{1,4,3,2}) {
        Buffer<float> ref(n*m),part(2*n*m),inj(m*4),a(m*8192),b(m*8192),y(m*8192),z(m*8192);
        Buffer<BF> bf(m*8192),test(m*8192);
        auto go=[&]{
            d.gemm_bf(x.p,w.p,ref.p,m,n,k);
            d.bf_input=x.p;d.mid=part.p;
            d.out_parts(w.p,m);
            hc80::norm<true,false,0,false,false,true><<<dim3(4,m),512,0,d.stream>>>(
                a.p,norm.p,y.p,bf.p,ref.p,inj.p);
            hc80::norm<true,false,0,false,true><<<dim3(4,m),512,0,d.stream>>>(
                b.p,norm.p,z.p,test.p,part.p,inj.p);
            check(cudaGetLastError());
        };
        cudaGraph_t g;cudaGraphExec_t exec;
        for(int seed=0;seed<5;++seed) {
            for(size_t i=0;i<x.n;++i)x[i]=BF(sample(19*i+7*seed)*std::ldexp(1.f,int(i%7)-3));
            for(size_t i=0;i<inj.n;++i)inj[i]=sample(i+257);
            for(size_t i=0;i<a.n;++i)a[i]=b[i]=sample(3*i+seed);
            if(!seed)go();
            else {
                if(seed==1){
                    check(cudaStreamBeginCapture(d.stream,cudaStreamCaptureModeThreadLocal));
                    go();
                    check(cudaStreamEndCapture(d.stream,&g)); check(cudaGraphInstantiate(&exec,g,0));
                }
                check(cudaGraphLaunch(exec,d.stream));
            }
            check(cudaStreamSynchronize(d.stream));
            for(int i=0;i<n*m;++i) {
                float v=part[i]+part[n*m+i];
                if(std::memcmp(ref.p+i,&v,4)) {
                    std::fprintf(stderr,"FAIL cublas order m=%d seed=%d at %d\n",m,seed,i);return 2;
                }
            }
            if(std::memcmp(a.p,b.p,a.n*sizeof(float)) || std::memcmp(y.p,z.p,y.n*sizeof(float))
               || std::memcmp(bf.p,test.p,bf.n*sizeof(BF))) {
                std::fprintf(stderr,"FAIL split residual m=%d seed=%d\n",m,seed);return 3;
            }
        }
        check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(g));
        std::printf("PASS m=%d projection, residual, norm and BF16, eager + 4 replays\n",m);
    }
}
