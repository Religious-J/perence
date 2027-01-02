#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/prompt.cuh"
#include "../kernels/experts.cuh"
#include "../kernels/history.cuh"
#include "../kernels/gate.cuh"
#include "../../perence-a100/kernels/machine.cuh"
#include "../../perence-a100/kernels/verify.cuh"
#include "../kernels/bf_decode.cuh"
#include <cstring>
using namespace verification;
constexpr int L=3,Rows=4;
struct State {
    float *state,*out,*saved,*qkv,*side;
    BF *packed;
    Transition *trace;
    explicit State(Device &d):state(d.alloc<float>(state_words*L)),out(d.alloc<float>(Rows*4096)),
        saved(d.alloc<float>(Rows*8192)),qkv(d.alloc<float>(12288*Rows)),side(d.alloc<float>(64*Rows)),
        packed(d.alloc<BF>(4096*Rows)),trace(d.alloc<Transition>((L+1)*8)){}
};
template<typename T>
static void same(const char *s,T *a,T *b,int count) {
    std::vector<T> aa(count),bb(count);
    check(cudaMemcpy(aa.data(),a,sizeof(T)*count,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(bb.data(),b,sizeof(T)*count,cudaMemcpyDeviceToHost));
    if(std::memcmp(aa.data(),bb.data(),count*sizeof(T))) {
        int i=0;
        while(i<count && !std::memcmp(&aa[i],&bb[i],sizeof(T)))i++;
        std::fprintf(stderr,"FAIL %s offset=%d\n",s,i);std::exit(5);
    }
}
template<class T>
__global__ void fill(T *p,int n,unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        unsigned t=unsigned(i)+seed;
        t=((t>>16)^t)*0x45d9f3bu;t=((t>>16)^t)*0x45d9f3bu;
        p[i]=T((int(t>>16)-32768)*0x1p-20f);
    }
}
int main() {
    Device d;check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    auto s=d.stream;
    State ref(d),got(d);
    auto make=[&](int n,int seed) {
        auto *p=d.alloc<BF>(n);
        fill<<<(n+255)/256,256,0,s>>>(p,n,seed);
        return p;
    };
    auto *x=make(Rows*2048,1),*w=make(12288*2048*L,392),*side=make(64*2048*L,7);
    auto *filter=make(8192*4,802),*g=make(32,9),*bias=make(32,5);
    auto *history=d.alloc<float>(conv_words);
    fill<<<conv_words/256,256,0,s>>>(history,conv_words,62);
    auto *rows=d.alloc<Row>(Rows);auto *plan=d.alloc<Schedule>(1);
    check(cudaMemsetAsync(rows,0,sizeof(Row)*Rows,s));
    auto *qw=d.alloc<int8_t>(12288*2048),*qx=d.alloc<int8_t>(Rows*2048);
    auto *sw=d.alloc<float>(12288),*sx=d.alloc<float>(Rows),*raw=d.alloc<float>(Rows*2048);
    auto *tmp=d.alloc<float>(12288*2048);
    fill<<<12288*8,256,0,s>>>(tmp,12288*2048,854);
    check(hopper::quantize(s,tmp,qw,sw,12288,2048));
    for(bool row:{false,true}) {
        auto run=[&](State z,int j,bool fast) {
            auto main_w=w+j*12288*2048,side_w=side+j*64*2048;
            if(row) {
                check(hc80::linked_side(s,raw,x,side_w,z.side,qx,sx,nullptr,Rows,64));
                if(fast) check(hopper::row_qkv(s,qx,sx,qw,sw,z.qkv));
                else check(hopper::linear_q(s,qx,sx,qw,sw,z.qkv,Rows,12288,2048));
            } else check(hopper::verify_pipeline(s,x,main_w,side_w,z.qkv,z.side,Rows,12288,64));
            if(fast) {
                check(linked_four<L>(s,rows,z.qkv,filter,history,z.saved,z.side,g,bias,
                                      z.state+j*state_words,z.out,z.trace,plan,j));
                check(hopper::linked_pack(s,z.out,z.qkv,filter,z.packed));
            } else {
                single<L><<<dim3(8,32),320,0,s>>>(rows,Rows,z.qkv,filter,history,z.saved,
                    z.side,g,bias,z.state+j*state_words,z.out,z.trace,plan,j);
                hopper::delta_pack_rows<<<dim3(8,Rows),128,0,s>>>(z.out,z.qkv,filter,z.packed);
            }
            check(cudaGetLastError());
        };
        auto check_layout=[](cudaGraph_t graph) {
            size_t count=0;
            check(cudaGraphGetNodes(graph,nullptr,&count));
            std::vector<cudaGraphNode_t> nodes(count);
            check(cudaGraphGetNodes(graph,nodes.data(),&count));
            int linked=0,plain=0;
            for(auto node:nodes) {
                cudaGraphNodeType type;
                check(cudaGraphNodeGetType(node,&type));
                if(type!=cudaGraphNodeTypeKernel) continue;
                cudaKernelNodeParams params{};
                check(cudaGraphKernelNodeGetParams(node,&params));
                if(params.func==reinterpret_cast<void*>(single<L,true>)) {
                    // One CTA per half-head. Each CTA can fetch the previous
                    // state while the BF16 QKV projection is finishing.
                    if(params.gridDim.x*params.gridDim.y!=64 || params.blockDim.x<640) {
                        std::fprintf(stderr,"unexpected GDN grid %ux%u block %u\n",
                                     params.gridDim.x,params.gridDim.y,params.blockDim.x);
                        std::exit(6);
                    }
                    ++linked;
                }
                if(params.func==reinterpret_cast<void*>(single<L>)) {
                    if(params.gridDim.x!=8 || params.gridDim.y!=32 || params.blockDim.x!=320) std::exit(7);
                    ++plain;
                }
            }
            if(plain!=L || linked!=L) std::exit(8);
        };
        auto capture=[&](auto f) {
            cudaGraph_t t;cudaGraphExec_t e;
            check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));f();
            check(cudaStreamEndCapture(s,&t));check_layout(t);check(cudaGraphInstantiate(&e,t,0));check(cudaGraphDestroy(t));
            return e;
        };
        auto init=[&](int k) {
            Schedule q{};
            q.base=k%(L+1);
            q.width=8;
            q.take[0]={0,k};
            check(cudaMemcpyAsync(plan,&q,sizeof(q),cudaMemcpyHostToDevice,s));
            fill<<<Rows*2048/256,256,0,s>>>(x,Rows*2048,5777*k+123);
            fill<<<Rows*2048/256,256,0,s>>>(raw,Rows*2048,5777*k+123);
            for(auto &p:{ref,got}) {
                fill<<<state_words*L/256,256,0,s>>>(p.state,state_words*L,131);
                int n=sizeof(Transition)*(L+1)*8/sizeof(float);
                fill<<<(n+255)/256,256,0,s>>>(reinterpret_cast<float*>(p.trace),n,2193);
            }
            check(cudaStreamSynchronize(s));
        };
        auto duo=[&]{
            for(int j=0;j<L;j++) {
                run(ref,j,false);
                run(got,j,true);
            }
        };
        auto graph=capture(duo);
        for(int take:{0,1,2,3,4,5,6,7,8}) {
            init(take);
            if(!take) duo();
            else check(cudaGraphLaunch(graph,s));
            check(cudaStreamSynchronize(s));
            same("QKV",ref.qkv,got.qkv,12288*Rows);
            same("side",ref.side,got.side,64*Rows);
            same("norm",ref.packed,got.packed,4096*Rows);
            same("GDN output",ref.out,got.out,4096*Rows);
            same("history",ref.saved,got.saved,8192*Rows);
            same("state",ref.state,got.state,L*state_words);
            same("trace",ref.trace,got.trace,(L+1)*8);
            std::printf("PASS GDN take=%d state, history, trace, FP32 output and BF16 pack\n",take);
        }
        check(cudaGraphExecDestroy(graph));
        std::printf("PASS %s QKV to linked GDN\n",row?"row FP8":"official");
    }
}
