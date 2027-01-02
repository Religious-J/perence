// Check each BF16 boundary against the materialized FP32 path, including
// the state used by later decode calls. Inputs differ on every graph replay.
#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/prompt.cuh"
#include "../kernels/experts.cuh"
#include "../kernels/history.cuh"
#include "../kernels/gate.cuh"
#include "../../perence-a100/kernels/machine.cuh"
#include "../../perence-a100/kernels/delta.cuh"
#include "../kernels/bf_decode.cuh"

constexpr int Max=1024,State=32*128*128,History=3*8192;
template<class T>
__global__ void init_values(T *dst,int n,unsigned seed,float *ref=nullptr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned t=unsigned(i)+seed;
    t=((t>>16)^t)*0x45d9f3bu;t=((t>>16)^t)*0x45d9f3bu;
    dst[i]=T((int(t>>16)-32768)*0x1p-18f);
    if(ref) ref[i]=float(dst[i]);
}
__global__ void init_rows(Row *rows,int m) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<m)rows[i]={0,i,i,0,0,0,0,0};
}
__global__ void diff(const unsigned *a,const unsigned *b,int words,int *first) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<words && a[i]!=b[i])atomicMin(first,i);
}
struct Result {
    float *state,*history,*rec,*res,*inv,*query,*scale;
    BF *pack,*kv,*normalized;
    int8_t *values;
    explicit Result(Device &d):
        state(d.alloc<float>(State)),history(d.alloc<float>(History)),rec(d.alloc<float>(4096*Max)),
        res(d.alloc<float>(8192*Max)),inv(d.alloc<float>(4*Max)),query(d.alloc<float>(4096*Max)),
        scale(d.alloc<float>(4*Max)),pack(d.alloc<BF>(4096*Max)),kv(d.alloc<BF>(1024*Max)),
        normalized(d.alloc<BF>(8192*Max)),values(d.alloc<int8_t>(1024*Max)) {}
    void reset(cudaStream_t s,int m,int seed) {
        init_values<<<State/256,256,0,s>>>(state,State,509+seed);
        init_values<<<History/256,256,0,s>>>(history,History,777+seed);
        init_values<<<m*32,256,0,s>>>(res,m*8192,662+seed);
    }
};
int main() {
    Device d;check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    auto s=d.stream;Result a(d),b(d);
    auto *raw=d.alloc<BF>(Max*12288),*norm=d.alloc<BF>(8192*4);
    auto *expanded=d.alloc<float>(Max*12288),*side=d.alloc<float>(64*Max);
    auto *aux=d.alloc<float>(8192*Max),*output=d.alloc<float>(4096*Max);
    auto *workspace=d.alloc<unsigned char>(delta_bytes(Max));
    auto *rows=d.alloc<Row>(Max);auto *pages=d.alloc<int>(4),*top=d.alloc<int>(Max*512),*err=d.alloc<int>(1);
    const int mapping[]={2,3,0,1};
    check(cudaMemcpyAsync(pages,mapping,sizeof(mapping),cudaMemcpyHostToDevice,s));
    init_values<<<128,256,0,s>>>(norm,8192*4,585);
    init_rows<<<4,256,0,s>>>(rows,Max);
    check(cudaMemsetAsync(top,0,Max*512*sizeof(int),s));
    for(int m:{256,272,512,768,1008,1024}) {
        auto same=[&](const char *name,auto *left,auto *right,int count) {
            int n=count*sizeof(*left)/4;
            check(cudaMemsetAsync(err,0x7f,4,s));
            diff<<<(n+255)/256,256,0,s>>>(reinterpret_cast<unsigned*>(left),reinterpret_cast<unsigned*>(right),n,err);
            int at;check(cudaMemcpyAsync(&at,err,4,cudaMemcpyDeviceToHost,s));check(cudaStreamSynchronize(s));
            if(at<n){std::fprintf(stderr,"FAIL %s m=%d first word %d\n",name,m,at);std::exit(2);}
        };
        auto gdn=[&] {
            fast_gdn<30>(s,rows,1,m,expanded,norm,a.history,aux,side,norm,norm+64,a.state,a.rec,workspace);
            delta_norm<<<dim3(8,m),128,0,s>>>(a.rec,expanded,norm,output);
            to_bf16<<<m*4,256,0,s>>>(output,a.pack,m*4096);
            a100_delta::factors<false,true><<<dim3(16,m/16),256,0,s>>>(m,raw,side,norm,norm+64,
                reinterpret_cast<a100_delta::Tile*>(workspace),nullptr,rows,norm,b.history,aux);
            a100_delta::recur<30>(s,rows,1,m,aux,b.state,b.rec,workspace);
            hopper::delta_pack_rows<<<dim3(8,m),128,0,s>>>(b.rec,raw,norm,b.pack);
            hc80::norm<true,true><<<dim3(4,m),512,0,s>>>(a.res,norm,a.inv,a.normalized,expanded,side);
            hc80::norm<true,true,0,false,false,false,true><<<dim3(4,m),512,0,s>>>(
                b.res,norm,b.inv,b.normalized,raw,side);
        };
        auto qsa=[&](auto ref,auto got) {
            qkv_store<<<dim3(18,m),128,0,s>>>(rows,pages,expanded,norm,norm+256,a.query,ref);
            qkv_store<<<dim3(18,m),128,0,s>>>(rows,pages,raw,norm,norm+256,b.query,got);
            sparse80::short_attention(s,rows,pages,expanded,a.query,ref,top,output,m,aux);
            to_bf16<<<m*4,256,0,s>>>(output,a.pack,m*4096);
            auto bytes=sparse80::short_bytes<decltype(got),BF>();
            if(!bytes)std::exit(4);
            sparse80::grouped<true,4><<<m*2,128,bytes,s>>>(rows,pages,raw,b.query,got,top,b.pack,nullptr);
        };
        auto packed=[&] {qsa(hopper::History{a.values,a.scale},hopper::History{b.values,b.scale});};
        auto plain=[&] {qsa(a.kv,b.kv);};
        for(int kind=0;kind<3;++kind) {
            auto run=[&]{if(!kind)gdn();else if(kind==1)plain();else packed();check(cudaGetLastError());};
            cudaGraph_t graph;cudaGraphExec_t exec;
            for(int seed=0;seed<3;++seed) {
                a.reset(s,m,seed);b.reset(s,m,seed);
                init_values<<<m*48,256,0,s>>>(raw,m*12288,seed*773+122,expanded);
                init_values<<<m/4,256,0,s>>>(side,m*64,seed*551+133);
                if(seed==0)run();
                else {
                    if(seed==1){
                        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));run();
                        check(cudaStreamEndCapture(s,&graph));check(cudaGraphInstantiate(&exec,graph,0));
                        check(cudaGraphDestroy(graph));
                    }
                    check(cudaGraphLaunch(exec,s));
                }
                if(!kind) {
                    same("history",a.history,b.history,History);same("state",a.state,b.state,State);
                    same("recurrence",a.rec,b.rec,m*4096);same("residual",a.res,b.res,m*8192);
                    same("inverse",a.inv,b.inv,m*4);same("norm",a.normalized,b.normalized,m*8192);
                } else {
                    same("query",a.query,b.query,m*4096);
                    // Compare only the pages written by this prompt, in logical order.
                    for(int p=0;p*256<m;++p){
                        int base=mapping[p]*256,n=std::min(256,m-p*256);
                        if(kind==1)same("BF16 KV",a.kv+base*1024,b.kv+base*1024,n*1024);
                        else {
                            same("FP8 KV",a.values+base*1024,b.values+base*1024,n*1024);
                            same("scales",a.scale+base*4,b.scale+base*4,n*4);
                        }
                    }
                }
                same("packed",a.pack,b.pack,m*4096);
            }
            check(cudaGraphExecDestroy(exec));
        }
        std::printf("PASS m=%d GDN+state, residual, QSA BF16/FP8 KV and packed outputs, eager+2 replays\n",m);
    }
}
