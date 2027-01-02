// Regression for [half][row][channel] projection results fused into residual norm.
#include "check.cuh"
#include <cuda.h>
#include "../kernels/engine.cu"
#include <cstring>

// The custom projection is restricted to a linked, four-row H20 graph.
// An unlinked, shorter or unvalidated graph keeps the original cuBLAS path.
static void check_dispatch(Engine &d,const BF *w,int m,bool linked,bool eligible) {
    d.h20={eligible,eligible};
    cudaGraph_t g;
    check(cudaStreamBeginCapture(d.stream,cudaStreamCaptureModeThreadLocal));
    d.out_parts(w,m,linked);
    check(cudaStreamEndCapture(d.stream,&g));
    size_t count=0;
    check(cudaGraphGetNodes(g,nullptr,&count));
    std::vector<cudaGraphNode_t> nodes(count);
    check(cudaGraphGetNodes(g,nodes.data(),&count));
    int custom=0;
    for(auto node:nodes) {
        cudaGraphNodeType type;
        check(cudaGraphNodeGetType(node,&type));
        if(type!=cudaGraphNodeTypeKernel) continue;
        // The cuBLAS fallback can contain driver-loaded kernels with no
        // registered CUDA Runtime function. Inspect both via the driver.
        CUDA_KERNEL_NODE_PARAMS p{};
        if(cuGraphKernelNodeGetParams(node,&p)!=CUDA_SUCCESS) std::exit(8);
        if(p.blockDimX==128 && p.gridDimX==64 && p.sharedMemBytes==5*4*9216) custom++;
    }
    check(cudaGraphDestroy(g));
    if(custom!=int(m==4 && linked && eligible)) {
        std::fprintf(stderr,"out4 m=%d linked=%d eligible=%d found=%d\n",m,int(linked),int(eligible),custom);
        std::exit(5);
    }
}

int main() {
    Engine d;
    check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    check(cublasCreate(&d.handle));check(cublasSetStream(d.handle,d.stream));
    check(cublasSetWorkspace(d.handle,d.alloc<uint8_t>(32<<20),32<<20));
    constexpr int k=4096,n=2048;
    Buffer<BF> w(n*k),x(4*k),norm(8192);
    // Separate batches begin halfway through each K row. Cover every
    // 64-column boundary, including K=2047, 2048 and 4095.
    for(size_t i=0;i<w.n;i++) w[i]=BF(sample(13*i+7)*.025f);
    for(int shift=0;shift<16;shift++) {
        for(size_t i=0;i<x.n;i++) x[i]=BF(0.f);
        Buffer<float> out(8*n);
        for(int row=0;row<4;row++) for(int half=0;half<2;half++) {
            int p=(row*8+shift/2)*64+(shift%2)*63;
            x[row*k+half*2048+p]=BF(1.f);
        }
        check(hopper::project_out4(d.stream,x.p,w.p,out.p));
        check(cudaStreamSynchronize(d.stream));
        for(int row=0;row<4;row++) for(int half=0;half<2;half++) for(int col=0;col<n;col++) {
            int p=(row*8+shift/2)*64+(shift%2)*63;
            if(out[(half*4+row)*n+col]!=float(w[col*k+half*2048+p])) return 9;
        }
    }
    for(size_t i=0;i<norm.n;++i) norm[i]=BF(sample(23*i+5)*.125f);
    for(int m:{1,4,3,2}) {
        Buffer<float> ref(n*m),part(2*n*m),inj(m*4),a(m*8192),b(m*8192),y(m*8192),z(m*8192);
        Buffer<BF> bf(m*8192),test(m*8192);
        Buffer<float> original(2*n*m);
        d.bf_input=x.p;d.mid=part.p;
        for(bool link:{false,true}) for(bool eligible:{false,true})
            check_dispatch(d,w.p,m,link,eligible);
        auto go=[&]{
            d.gemm_bf(x.p,w.p,ref.p,m,n,k);
            d.mid=original.p;
            d.out_parts(w.p,m);
            d.mid=part.p;
            d.out_parts(w.p,m,true);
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
            if(std::memcmp(original.p,part.p,part.n*sizeof(float))) {
                std::fprintf(stderr,"FAIL FP32 partials m=%d seed=%d\n",m,seed);return 6;
            }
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
        if(m!=4) continue;
        // As in GDN, mid is first the producer input, then both output halves.
        Buffer<float> qkv(4*12288),raw(4*k);
        Buffer<BF> linked(4*k);
        auto chained=[&]{
            hopper::delta_pack_rows<<<dim3(8,4),128,0,d.stream>>>(raw.p,qkv.p,norm.p,x.p);
            d.bf_input=x.p;d.mid=original.p;
            d.out_parts(w.p,4);
            hc80::norm<true,false,0,false,true><<<dim3(4,4),512,0,d.stream>>>(
                a.p,norm.p,y.p,bf.p,original.p,inj.p);
            check(cudaMemcpyAsync(part.p,raw.p,raw.n*sizeof(float),cudaMemcpyDeviceToDevice,d.stream));
            check(hopper::linked_pack(d.stream,part.p,qkv.p,norm.p,linked.p));
            d.bf_input=linked.p;d.mid=part.p;
            d.out_parts(w.p,4,true);
            check(hc80::linked_out_norm(d.stream,b.p,norm.p,z.p,test.p,part.p,inj.p));
        };
        check(cudaStreamBeginCapture(d.stream,cudaStreamCaptureModeThreadLocal));
        chained();
        check(cudaStreamEndCapture(d.stream,&g));check(cudaGraphInstantiate(&exec,g,0));
        for(int seed=0;seed<10;++seed) {
            for(size_t i=0;i<qkv.n;i++) qkv[i]=sample(i+73*seed);
            for(size_t i=0;i<raw.n;i++) raw[i]=sample(17*i+103*seed);
            for(size_t i=0;i<inj.n;i++) inj[i]=sample(i+211*seed);
            for(size_t i=0;i<a.n;i++) a[i]=b[i]=sample(3*i+79*seed);
            if(!seed) chained();
            else check(cudaGraphLaunch(exec,d.stream));
            check(cudaStreamSynchronize(d.stream));
            if(std::memcmp(a.p,b.p,a.n*sizeof(float)) || std::memcmp(y.p,z.p,y.n*sizeof(float)) ||
               std::memcmp(bf.p,test.p,bf.n*sizeof(BF)) || std::memcmp(x.p,linked.p,x.n*sizeof(BF)) ||
               std::memcmp(original.p,part.p,part.n*sizeof(float))) {
                std::fprintf(stderr,"FAIL linked producer/consumer seed=%d\n",seed);return 7;
            }
        }
        check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(g));
        std::printf("PASS linked GDN pack, projection and HC norm, eager + 9 replays\n");
    }
}
