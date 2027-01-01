// H20 medium batches use different tile heights for block and row FP8.
// Check the full reduced FP32 output, including the BF16 shared-expert
// region, before and after CUDA graph capture.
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


constexpr int Count=8,V=2;
void trial(Inputs &w,cudaStream_t s,int m,bool block,bool measure) {
    const int n=m*hidden;
    Buffer<int8_t> x(n);
    Buffer<float> raw(n),xs(m),scores(m*routes),gate(m),y(n+Guard),ref(n+Guard);
    Buffer<int> ids(m*routes*Count),bad(1);
    const int bound=bytes(m);
    Buffer<unsigned char> space(bound+Guard);
    init8<<<(n+255)/256,256,0,s>>>(x.p,n,43);
    init_scale<<<(n+255)/256,256,0,s>>>(raw.p,n,11);
    init_scale<<<(m+255)/256,256,0,s>>>(xs.p,m,139);
    init_scale<<<(m*routes+255)/256,256,0,s>>>(scores.p,m*routes,177);
    init_scale<<<(m+255)/256,256,0,s>>>(gate.p,m,2);
    check_cuda(cudaStreamSynchronize(s));
    for(int z=0;z<Count;z++){
        for(int i=0;i<m*routes;i++){
            int r=i/routes,j=i%routes;
            int h= mix_bits(r*2341+z)%256,d=(mix_bits(r+165)%128)*2+1;
            int e;
            if(z==0)e=(i<256?i:j);
            else if(z<2)e=(r%2+j)%256;
            else if(z<6)e=(h+d*j)%256;
            else e=((r/4)*11+j)%64;
            ids[z*m*routes+i]=e;
        }
    }
    auto run=[&](float *out,int k,int z){
        auto ws=layout(space.p,m,block,k!=0);
        Routes plan{ids.p+z*m*routes};
        plan.h20_batch=k!=0;
        if(block){
            plan.block_input=raw.p;
            plan.bf16_shared=true;
            check_cuda(cudaMemsetAsync(ws.terms+m*8*hidden,0x3a,n*sizeof(float),s));
        }
        const auto &r=w.routed,&a=w.shared;
        check_cuda(execute(s,x.p,xs.p,plan,scores.p,r.gu,r.gs,r.down,r.ds,out,m,space.p,
                          a.gu,a.gs,a.down,a.ds,gate.p,nullptr));
    };
    cudaGraphExec_t exec[V];
    for(int k=0;k<V;k++){
        run(y.p,k,0);
        check_cuda(cudaStreamSynchronize(s));
        cudaGraph_t g;
        check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int z=0;z<Count;z++)run(k?y.p:ref.p,k,z);
        check_cuda(cudaStreamEndCapture(s,&g));
        check_cuda(cudaGraphInstantiate(exec+k,g,0));check_cuda(cudaGraphDestroy(g));
    }
    auto prime=[&](float *out){
        check_cuda(cudaMemsetAsync(space.p,0xca,space.n,s));
        check_cuda(cudaMemsetAsync(out,0xff,(n+Guard)*sizeof(float),s));
    };
    for(int z=-1;z<Count;z++){
        check_cuda(cudaMemsetAsync(bad.p,0x7f,sizeof(int),s));
        for(int k=0;k<V;k++){
            auto out=k?y.p:ref.p;
            prime(out);
            if(z<0)check_cuda(cudaGraphLaunch(exec[k],s));
            else run(out,k,z);
            compare<<<(n+Guard+255)/256,256,0,s>>>(ref.p,out,n,bad.p);
        }
        check_cuda(cudaStreamSynchronize(s));
        if(bad[0]<n+Guard) {
            int i=bad[0];
            std::fprintf(stderr,"FAIL block=%d m=%d pattern=%d at %d %a vs %a\n",block,m,z,i,ref[i],y[i]);std::exit(6);
        }
        for(int j=bound;j<bound+Guard;j++)if(space[j]!=0xca)std::exit(3);
    }
    if(measure) {
        cudaEvent_t begin,end;
        check_cuda(cudaEventCreate(&begin));check_cuda(cudaEventCreate(&end));
        float ms[V][9];
        for(int i=-2;i<9;i++)for(int v=0;v<V;v++){
            int k=(i+2+v)%V;
            check_cuda(cudaEventRecord(begin,s));
            for(int r=0;r<3;r++)check_cuda(cudaGraphLaunch(exec[k],s));
            check_cuda(cudaEventRecord(end,s));check_cuda(cudaEventSynchronize(end));
            if(i>=0)check_cuda(cudaEventElapsedTime(ms[k]+i,begin,end));
        }
        std::printf("%s m=%d us",block?"block":"row",m);
        for(auto &t:ms){std::sort(t,t+9);std::printf(" %.2f",t[4]*1000/(Count*3));}
        std::puts("");std::fflush(stdout);
        check_cuda(cudaEventDestroy(begin));check_cuda(cudaEventDestroy(end));
    }
    for(auto e:exec)check_cuda(cudaGraphExecDestroy(e));
}
}
int main(int argc,char**) {
    for(int m=1;m<=8192;m++){
        for(bool block:{false,true}) {
            int base=tile_height(m,block);
            int expected=block && m>112 && m<=192?8:
                         !block && m>192 && m<=256?16:base;
            if(tile_height(m,block,true)!=expected)return 21;
            int heads=std::min(256,m*routes);
            if(capacity(m,block,true)!=heads+(m*routes-heads)/expected)return 22;
            for(bool tuned:{false,true}) {
                size_t tail=size_t(m)*(total*(hidden*sizeof(float)+width+4*sizeof(float))+routes*sizeof(int));
                if(bytes(m)<tail+(capacity(m,block,tuned)+1)*sizeof(int4))return 23;
            }
        }
        if(bytes(m)<=bytes(m-1))return 24;
    }
    Inputs w;
    cudaStream_t s;
    check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    for(bool block:{true,false})
        for(int m:{112,113,114,120,128,144,160,191,192,193,196,208,224,240,252,255,256,257})
            trial(w,s,m,block,argc>1);
    check_cuda(cudaStreamDestroy(s));
    std::puts("PASS H20 batch tile layouts, routed/shared FP32 outputs and graphs");
}
