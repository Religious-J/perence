// End-to-end native row FP8 MoE with worst-case tile counts, partial tiles,
// skewed assignment and graph replay. Compare every reduced float bit.
#include "check.cuh"
#include "../kernels/experts.cuh"

namespace {
using namespace hopper::experts;
constexpr int Guard=128;
__global__ void init8(int8_t *x,int n,unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned a=seed+i;
    a=(a^(a>>16))*0x7feb352du;
    a=(a^(a>>15))*0x846ca68bu;
    x[i]=int8_t((a>>24)&0xbf);
}
__global__ void init_scale(float *s,int n,unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)s[i]=float(13+((i*1531+seed)%411))*0x1p-10f;
}
__global__ void compare(const float *ref,const float *got,int n,int *bad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n+Guard && (__float_as_uint(ref[i])!=__float_as_uint(got[i]) ||
        (i<n && !isfinite(got[i])))) atomicMin(bad,i);
}
struct Inputs {
    Buffer<int8_t> gu{257*hidden*2*width},down{257*hidden*width};
    Buffer<float> gs{257*2*width},ds{257*hidden};
    Panel routed{gu.p,gs.p,down.p,ds.p};
    Panel shared{gu.p+256*hidden*2*width,gs.p+256*2*width,
                 down.p+256*hidden*width,ds.p+256*hidden};
    Inputs() {
        init8<<<(gu.n+255)/256,256>>>(gu.p,gu.n,877);
        init8<<<(down.n+255)/256,256>>>(down.p,down.n,335);
        init_scale<<<(gs.n+255)/256,256>>>(gs.p,gs.n,22);
        init_scale<<<(ds.n+255)/256,256>>>(ds.p,ds.n,7);
        check_cuda(cudaDeviceSynchronize());
    }
};

void check_prompt(Inputs &weights,cudaStream_t s,int m,int active,bool timing) {
    const int n=m*hidden;
    Buffer<int8_t> x(n);
    Buffer<float> xs(m),scores(m*routes),gate(m),y(n+Guard),ref(n+Guard);
    Buffer<int> ids(m*routes),bad(1);
    Buffer<unsigned char> space(bytes(m)+Guard);
    init8<<<(n+255)/256,256,0,s>>>(x.p,n,43);
    init_scale<<<(m+255)/256,256,0,s>>>(xs.p,m,139);
    init_scale<<<(m*routes+255)/256,256,0,s>>>(scores.p,m*routes,177);
    init_scale<<<(m+255)/256,256,0,s>>>(gate.p,m,2);
    check_cuda(cudaStreamSynchronize(s));
    auto assign=[&](int offset) {
        for(int i=0;i<m;i++){
            unsigned start=mix_bits(13*i+7+offset)%active,stride=(mix_bits(i+206)%128)*2+1;
            for(int j=0;j<routes;j++){
                int id=(start+j*stride)%active;
                // First 32 tokens hit every expert once. Fill the rest in
                // groups of 32 assignments to maximize the plan length.
                if(!offset) id=i<32?i*routes+j:(((i-32)/32)*8+j)%256;
                else if(active==128 && j>=2)id+=128;
                ids[i*routes+j]=id;
            }
        }
    };
    auto compute=[&](float *out,bool fast){
        Routes plan{ids.p};
        plan.h20_prefill=fast;
        const auto &r=weights.routed,&a=weights.shared;
        check_cuda(execute(s,x.p,xs.p,plan,scores.p,r.gu,r.gs,r.down,r.ds,out,m,space.p,
                          a.gu,a.gs,a.down,a.ds,gate.p,nullptr));
    };
    if(!compact_prompt(m))std::exit(7);
    assign(0);
    compute(y.p,false);
    compute(y.p,true);
    check_cuda(cudaStreamSynchronize(s));
    cudaGraphExec_t exec[2];
    for(int k=0;k<2;k++) {
        cudaGraph_t g;
        check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        compute(k?y.p:ref.p,k!=0);
        check_cuda(cudaStreamEndCapture(s,&g));
        check_cuda(cudaGraphInstantiate(exec+k,g,0));check_cuda(cudaGraphDestroy(g));
    }
    for(int offset:{0,13,96}) {
        assign(offset);
        for(int k=0;k<2;k++) {
            check_cuda(cudaMemsetAsync(space.p,0xca,space.n,s));
            check_cuda(cudaMemsetAsync(k?y.p:ref.p,0xff,(n+Guard)*sizeof(float),s));
            check_cuda(cudaGraphLaunch(exec[k],s));
            check_cuda(cudaStreamSynchronize(s));
            for(size_t j=bytes(m);j<space.n;++j)if(space[j]!=0xca)std::exit(3);
            auto out=k?y.p:ref.p;
            for(int j=n;j<n+Guard;j++)if(!std::isnan(out[j]))std::exit(4);
        }
        check_cuda(cudaMemsetAsync(bad.p,0x7f,sizeof(int),s));
        compare<<<(n+Guard+255)/256,256,0,s>>>(ref.p,y.p,n,bad.p);
        check_cuda(cudaStreamSynchronize(s));
        if(bad[0]<n+Guard) {
            int i=bad[0];
            std::fprintf(stderr,"FAIL m=%d active=%d at %d %a vs %a\n",m,active,i,ref[i],y[i]);
            std::exit(6);
        }
    }
    if(timing) {
        cudaEvent_t begin,end;
        check_cuda(cudaEventCreate(&begin));check_cuda(cudaEventCreate(&end));
        float ms[2][7];
        for(int i=-1;i<7;i++)for(int v=0;v<2;v++){
            int k=(i+1+v)%2;
            check_cuda(cudaEventRecord(begin,s));
            for(int r=0;r<9;r++)check_cuda(cudaGraphLaunch(exec[k],s));
            check_cuda(cudaEventRecord(end,s));check_cuda(cudaEventSynchronize(end));
            if(i>=0)check_cuda(cudaEventElapsedTime(ms[k]+i,begin,end));
        }
        std::printf("row m=%d active=%d us",m,active);
        for(auto &t:ms){std::sort(t,t+7);std::printf(" %.2f",t[3]*1000/9);}
        std::puts("");std::fflush(stdout);
        check_cuda(cudaEventDestroy(begin));check_cuda(cudaEventDestroy(end));
    }
    for(auto e:exec)check_cuda(cudaGraphExecDestroy(e));
}
}
int main(int argc,char**) {
    for(int m=1;m<=8192;m++)if(compact_prompt(m)!=(m>=992 && m<=4096))return 1;
    Inputs w;
    cudaStream_t s;check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    for(int a:{64,128,256})for(int m:{992,1024,1152,1535,1536,2048,2112,2304,3072,4096})
        check_prompt(w,s,m,a,argc>1);
    check_cuda(cudaStreamDestroy(s));
    std::puts("PASS native row FP8 prompt tiles, reduction, CUDA graphs, bounds");
}
