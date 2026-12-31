// Exact single-token recurrence across replays, including inactive slots.
#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/prompt.cuh"
#include "../kernels/experts.cuh"
#include "../kernels/history.cuh"
#include "../kernels/gate.cuh"
#include "../../perence-a100/kernels/machine.cuh"
#include "../../perence-a100/kernels/verify.cuh"
#include "../../perence-a100/kernels/delta.cuh"
#include "../kernels/bf_decode.cuh"
#include <cstring>

namespace {
constexpr int layers=3,slots=2;
struct Data {
    float *memory,*history,*raw,*side,*conv,*values;
    BF *packed;
    int8_t *q;
    float *scale,*y;
    explicit Data(Device &d):memory(d.alloc<float>(slots*layers*state_words)),
        history(d.alloc<float>(slots*conv_words)),raw(d.alloc<float>(12288)),side(d.alloc<float>(64)),
        conv(d.alloc<float>(8192)),values(d.alloc<float>(4096)),packed(d.alloc<BF>(4096)),
        q(d.alloc<int8_t>(4096)),scale(d.alloc<float>(1)),y(d.alloc<float>(2048)) {}
};
template<class T> void same(const char *name,const T *a,const T *b,int n) {
    std::vector<T> x(n),y(n);
    check(cudaMemcpy(x.data(),a,n*sizeof(T),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(),b,n*sizeof(T),cudaMemcpyDeviceToHost));
    for(int i=0;i<n;i++) if(!std::isfinite(float(x[i])) || std::memcmp(&x[i],&y[i],sizeof(T))) {
        std::fprintf(stderr,"FAIL %s offset=%d %a vs %a\n",name,i,float(x[i]),float(y[i]));
        std::exit(3);
    }
}
template<class T>
__global__ void init(T *x,unsigned n,unsigned seed,float scale) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        unsigned v=(seed+i)*0x9e3779b1u;
        v=(v^(v>>12))*0x85ebca6bu;
        x[i]=T((int(v>>16)-32768)*scale);
    }
}
}

int main() {
    Device d;
    check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    auto s=d.stream;
    Data ref(d),got(d);
    auto weights=[&](int n,int seed) {
        auto *p=d.alloc<BF>(n);
        init<<<(n+255)/256,256,0,s>>>(p,n,seed,0x1p-20f);
        return p;
    };
    auto *w=weights(12288*2048,77),*side=weights(64*2048,1183),*filter=weights(8192*4,93);
    auto *norm=weights(128,222),*decay=weights(32,11),*bias=weights(32,40);
    auto *x=d.alloc<BF>(2048);
    auto *row=d.alloc<Row>(1);
    auto *qw=d.alloc<int8_t>(12288*2048),*qx=d.alloc<int8_t>(2048);
    auto *sw=d.alloc<float>(12288),*sx=d.alloc<float>(1),*raw=d.alloc<float>(2048);
    auto *tmp=d.alloc<float>(12288*2048);
    init<<<12288*8,256,0,s>>>(tmp,12288*2048,88,0x1p-20f);
    check(hopper::quantize(s,tmp,qw,sw,12288,2048));
    for(bool fp8:{false,true}) {
        for(auto &z:{ref,got}) {
            init<<<slots*layers*state_words/256,256,0,s>>>(z.memory,slots*layers*state_words,7,0x1p-17f);
            init<<<slots*conv_words/256,256,0,s>>>(z.history,slots*conv_words,43,0x1p-16f);
        }
        check(cudaStreamSynchronize(s));
        auto run=[&] {
            for(auto *z:{&ref,&got}) {
                if(fp8) {
                    check(hc80::linked_side(s,raw,x,side,z->side,qx,sx,nullptr,1,64));
                    if(z==&ref) check(hopper::linear_q(s,qx,sx,qw,sw,z->raw,1,12288,2048));
                    else check(hopper::row_qkv(s,qx,sx,qw,sw,z->raw,1));
                } else check(hopper::verify_pipeline(s,x,w,side,z->raw,z->side,1,12288,64));
                if(z==&ref) {
                    fast_gdn<layers>(s,row,1,1,z->raw,filter,z->history,z->conv,z->side,decay,bias,
                                      z->memory+state_words,z->values,nullptr);
                    if(fp8) hopper::gate_quant<<<1,1024,0,s>>>(z->values,z->raw,norm,z->q,z->scale);
                    else hopper::delta_pack<<<8,128,0,s>>>(z->values,z->raw,norm,z->packed);
                } else {
                    check(hopper::decode_gdn<layers>(s,row,z->raw,filter,z->history,z->conv,z->side,
                                                      decay,bias,z->memory+state_words,z->values));
                    if(fp8) check(hopper::linked_gate(s,z->values,z->raw,norm,z->q,z->scale));
                    else check(hopper::linked_pack(s,z->values,z->raw,norm,z->packed,1));
                }
                if(fp8)check(hopper::linear_q(s,z->q,z->scale,qw,sw,z->y,1,2048,4096));
            }
        };
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        run();
        check(cudaStreamEndCapture(s,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
        check(cudaGraphDestroy(graph));
        for(int i=0;i<48;i++) {
            Row h{};
            h.slot=(i/3)%2;
            check(cudaMemcpyAsync(row,&h,sizeof(h),cudaMemcpyHostToDevice,s));
            init<<<8,256,0,s>>>(x,2048,1237*i+36,i%7?0x1p-15f:0.f);
            init<<<8,256,0,s>>>(raw,2048,1237*i+36,i%7?0x1p-15f:0.f);
            if(i%7) check(cudaGraphLaunch(exec,s)); else run();
            check(cudaStreamSynchronize(s));
            same("history",ref.history,got.history,slots*conv_words);
            same("convolution",ref.conv,got.conv,8192);
            same("values",ref.values,got.values,4096);
            if(fp8) {
                same("E4M3",ref.q,got.q,4096);
                same("activation scale",ref.scale,got.scale,1);
                same("output projection",ref.y,got.y,2048);
            } else same("norm",ref.packed,got.packed,4096);
            if(i<6 || i%4==3) same("state",ref.memory,got.memory,slots*layers*state_words);
        }
        check(cudaGraphExecDestroy(exec));
        std::printf("PASS single GDN, convolution, %s, state, alternating slots and graph replays\n",
                    fp8?"row FP8 + projection":"BF16 pack");
    }
}
