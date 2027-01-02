// Exercise both the original Device path and the fused DFlash2 verifier.
#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/prompt.cuh"
#include "../kernels/experts.cuh"
#include "../kernels/history.cuh"
#include "../kernels/gate.cuh"
#include "../../perence-a100/kernels/machine.cuh"
#include "../kernels/bf_decode.cuh"

static void exact(const char *name,const Buffer<float> &ref,const Buffer<float> &got,
                  int used,int m,int n) {
    for(size_t i=0;i<ref.n;i++) {
        if(!std::isfinite(ref.p[i]) || (i>=size_t(used) && ref.p[i]!=-123.25f)
            || std::memcmp(ref.p+i,got.p+i,sizeof(float))) {
            std::fprintf(stderr,"%s m=%d n=%d i=%zu ref=%a got=%a\n",
                         name,m,n,i,ref.p[i],got.p[i]);
            std::exit(3);
        }
    }
}

// Each load by eight consecutive lanes must address one aligned 128 B
// line. Across all four warps the two loads cover all eight output columns.
template<bool Head> static void weight_lines() {
    bool seen[8*2048/8]={};
    for(int i=0;i<8;i++) for(int t=0;t<128;t++) for(int half=0;half<2;half++) {
        int k=hopper::four_weight<Head>(t,half)+i*256;
        int line=hopper::four_weight<Head>(t&~7,half)+i*256;
        if(line%64 || k!=line+t%8*8 || k<0 || k>=8*2048 || seen[k/8])std::exit(7);
        seen[k/8]=true;
    }
    for(bool b:seen) if(!b)std::exit(8);
}

static void check_launch(cudaStream_t s,const BF *x,const BF *w,const BF *side,
                         float *out,float *aux,int m,int n,int width,bool four) {
    cudaGraph_t g;
    check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    check(hopper::verify_pipeline(s,x,w,side,out,aux,m,n,width));
    check(cudaStreamEndCapture(s,&g));
    size_t count=0;
    check(cudaGraphGetNodes(g,nullptr,&count));
    if(count!=1) std::exit(4);
    cudaGraphNode_t node;
    check(cudaGraphGetNodes(g,&node,&count));
    cudaKernelNodeParams p{};
    check(cudaGraphKernelNodeGetParams(node,&p));
    check(cudaGraphDestroy(g));
    if(four) {
        auto expected=width==64 ? hopper::verify_four_qkv<3> : hopper::verify_four_qkv<4>;
        if(p.func!=reinterpret_cast<void*>(expected)) {
            std::fprintf(stderr,"unexpected QKV weight policy for n=%d width=%d\n",n,width);
            std::exit(6);
        }
    }
    bool short_rows=m<4 && (width==64 || width==128 || width==640);
    if(short_rows && p.func!=reinterpret_cast<void*>(hopper::short_projection(m,width)))std::exit(7);
    if(p.gridDim.x!=unsigned((n+width)/8) || p.blockDim.x!=(four || short_rows?128u:256u)) {
        std::fprintf(stderr,"m=%d n=%d width=%d grid=%u threads=%u\n",m,n,width,p.gridDim.x,p.blockDim.x);
        std::exit(5);
    }
}

int main() {
    constexpr int k=2048;
    weight_lines<true>();weight_lines<false>();
    Device d;
    Buffer<BF> w(12288*k),side(640*k);
    for(size_t i=0;i<w.n;i++) w[i]=BF(sample(7*i+3));
    for(size_t i=0;i<side.n;i++) side[i]=BF(sample(11*i+1));
    Buffer<float> x(4*k);
    Buffer<BF> packed(4*(k+256));
    d.bf_input=d.alloc<BF>(4*(k+256));
    cudaStream_t linked;
    check(cudaStreamCreateWithFlags(&linked,cudaStreamNonBlocking));
    for(int m:{1,2,3,4}) for(int width:{64,128,640}) {
        int n=width==64?12288:9216;
        const BF *s=side.p+(640-width)*k;
        Matrix mat{nullptr,nullptr,n,k,false,w.p};
        Buffer<float> ref(m*n+16),got(m*n+16),aux(m*width+16),base(m*width+16);
        check_launch(linked,packed.p+256*m,w.p,s,got.p,aux.p,m,n,width,m==4);
        // An unfamiliar side shape must retain the general-purpose path.
        if(m==4) check_launch(linked,packed.p+256*m,w.p,s,got.p,aux.p,m,n,32,false);
        for(int seed:{1,2,3}) {
            for(int i=0;i<m*k;i++) x[i]=sample(293*i+seed*37+m)*std::ldexp(1.f,seed*(i%5-2));
            for(auto *p:{&ref,&got,&aux,&base}) std::fill_n(p->p,p->n,-123.25f);
            std::fill_n(got.p,m*n,NAN);
            std::fill_n(aux.p,m*width,NAN);
            // The HC output stores both FP32 and its paired BF16 conversion.
            for(int i=0;i<m*k;i++) packed[256*m+i]=BF(x[i]);
            check_cuda(cudaMemcpy(d.bf_input+256*m,packed.p+256*m,m*k*sizeof(BF),cudaMemcpyDefault));
            a100_project(d,x.p,s,base.p,m,width);
            round_bf16<<<(m*width+255)/256,256>>>(base.p,m*width);
            d.linear(x.p,mat,ref.p,m);
            hopper::verify_qkv<<<(n+width)/8,256>>>(packed.p+256*m,w.p,s,got.p,aux.p,m,n,width);
            check_cuda(cudaGetLastError());
            check_cuda(cudaDeviceSynchronize());
            exact("main",ref,got,m*n,m,n);
            exact("side",base,aux,m*width,m,width);
            std::fill_n(got.p,m*n,NAN);
            std::fill_n(aux.p,m*width,NAN);
            check(hopper::verify_pipeline(linked,packed.p+256*m,w.p,s,got.p,aux.p,m,n,width));
            check(cudaStreamSynchronize(linked));
            exact("linked main",ref,got,m*n,m,n);
            exact("linked side",base,aux,m*width,m,width);
        }
        std::printf("PASS m=%d n=%d side=%d seeds=3 bitwise+canary\n",m,n,width);
    }
    check(cudaStreamDestroy(linked));
}
