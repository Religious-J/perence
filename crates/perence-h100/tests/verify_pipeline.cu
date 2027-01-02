// Compare the normal HC + combined QKV path with the H20 overlapped verifier.
// Vary inputs between graph replays to expose dependencies on stale activations.
#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/prompt.cuh"
#include "../kernels/experts.cuh"
#include "../kernels/history.cuh"
#include "../kernels/gate.cuh"
#include "../../perence-a100/kernels/machine.cuh"
#include "../kernels/bf_decode.cuh"
#include <cstring>
#include "../../perence-a100/kernels/routing.cuh"
#include "../kernels/shared_bf16.cuh"
#include "../kernels/h20_verify.cuh"

struct State {
    float *qkv,*side,*inj,*raw,*aux;
    BF *packed,*tap;
    int *ready;
    explicit State(Device &d):
        qkv(d.alloc<float>(12288*4+64)),side(d.alloc<float>(640*4+64)),inj(d.alloc<float>(4*4)),
        raw(d.alloc<float>(2048*4+64)),aux(d.alloc<float>(8192*4)),
        packed(d.alloc<BF>(8192*4)),tap(d.alloc<BF>(10240*4)),ready(d.alloc<int>(1)){}
    void reset(int sentinel){
        check(cudaMemset(qkv,sentinel,(12288*4+64)*sizeof(float)));
        check(cudaMemset(side,sentinel,(640*4+64)*sizeof(float)));
        check(cudaMemset(tap,0,10240*4*sizeof(BF)));
        check(cudaMemset(raw,sentinel,(2048*4+64)*sizeof(float)));
    }
};
template<typename T>
static void same(const char *s,T *a,T *b,int count) {
    std::vector<T> aa(count),bb(count);
    check(cudaMemcpy(aa.data(),a,sizeof(T)*count,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(bb.data(),b,sizeof(T)*count,cudaMemcpyDeviceToHost));
    for(int i=0;i<count;++i){
        if(std::memcmp(&aa[i],&bb[i],sizeof(T)) || !std::isfinite(float(aa[i]))){
            std::fprintf(stderr,"FAIL %s offset=%d expected=%a got=%a\n",s,i,float(aa[i]),float(bb[i]));
            std::exit(5);
        }
    }
}
__global__ void inputs(float *p,int count,int seed){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count){unsigned t=unsigned(i+1)*2654435761u+unsigned(seed*33);p[i]=((int(t>>16)-32768)*0x1p-12f);}
}
__global__ void init_w(BF *p,int count,unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count){
        unsigned t=unsigned(i)+seed;
        t=((t>>16)^t)*0x45d9f3bu;t=((t>>16)^t)*0x45d9f3bu;
        p[i]=BF((int(t>>16)-32768)*0x1p-20f);
    }
}
struct Weights {
    BF *w,*side,*norm,*down,*up,*inject;
    explicit Weights(Device &d,int seed){
        auto fill=[&](int n){
            auto *p=d.alloc<BF>(n);
            init_w<<<(n+255)/256,256,0,d.stream>>>(p,n,seed++);
            return p;
        };
        w=fill(12288*2048);side=fill(640*2048);norm=fill(8192);
        down=fill(256*8192);up=fill(256*8192);inject=fill(4*8192);
    }
};

__global__ void tap_ref(const float *x,BF *tap){
    int i=blockIdx.x*256+threadIdx.x;
    tap[blockIdx.y*10240+i]=BF(x[blockIdx.y*2048+i]);
}

static void chain(cudaStream_t s,const Weights &w,State z,float *input,int m,int width,bool save,bool fast) {
    int n=width==64?12288:9216;
    BF *tap=save?z.tap+3*2048:nullptr;
    hc80::norm<false><<<dim3(4,m),512,0,s>>>(input,w.norm,z.aux,z.packed,nullptr,nullptr);
    if(fast) check(cudaMemsetAsync(z.ready,0xab,sizeof(int),s));
    if(fast) hc80::verify_links(s,w.down,w.up,w.inject,z.aux,z.qkv,z.inj,z.raw,m,z.packed,tap,width?nullptr:z.ready);
    else {
        hc80::apply<false>(s,w.down,w.up,w.inject,z.aux,z.qkv,z.inj,z.raw,m,z.packed);
        if(tap) tap_ref<<<dim3(8,m),256,0,s>>>(z.raw,tap);
    }
    auto *act=z.packed+256*m;
    if(width) {
        if(fast) check(hopper::verify_pipeline(s,act,w.w,w.side,z.qkv,z.side,m,n,width));
        else hopper::verify_qkv<<<(n+width)/8,256,0,s>>>(act,w.w,w.side,z.qkv,z.side,m,n,width);
    } else {
        BF *mid=act+m*2048;
        if(fast) check(hopper::project_verify(s,act,w.side,w.w,z.qkv,mid,m));
        else hopper::project_shared<hopper::Projection::Both>(s,z.raw,w.side,w.w,z.qkv,mid,m);
    }
    check(cudaGetLastError());
}
template<class F> static cudaGraphExec_t capture(cudaStream_t s,F f){
    cudaGraph_t g;cudaGraphExec_t e;
    check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));f();
    check(cudaStreamEndCapture(s,&g));check(cudaGraphInstantiate(&e,g,0));check(cudaGraphDestroy(g));
    return e;
}
// Verify dispatch independently of numerical results, including final HC
// (no injection) and incomplete speculative windows.
static void check_links(cudaStream_t s,const Weights &w,State z,int m,bool inject,bool route) {
    cudaGraph_t g;
    check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    hc80::verify_links(s,w.down,w.up,inject?w.inject:nullptr,z.aux,z.qkv,
                       inject?z.inj:nullptr,z.raw,m,z.packed,nullptr,route?z.ready:nullptr);
    check(cudaStreamEndCapture(s,&g));
    size_t count=0;
    check(cudaGraphGetNodes(g,nullptr,&count));
    std::vector<cudaGraphNode_t> nodes(count);
    check(cudaGraphGetNodes(g,nodes.data(),&count));
    int down=0,up=0,fused=0;
    for(auto node:nodes) {
        cudaGraphNodeType type;
        check(cudaGraphNodeGetType(node,&type));
        if(type!=cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams p{};
        check(cudaGraphKernelNodeGetParams(node,&p));
        if(p.gridDim.y==16 && p.gridDim.z==1 && p.gridDim.x==unsigned(inject?33:32)
           && p.blockDim.x==128) ++down;
        if(p.gridDim.y!=1 || p.gridDim.z!=1) continue;
        if(p.gridDim.x==130 && p.blockDim.x==512) ++fused;
        if(p.func==reinterpret_cast<void*>(hc80::verify_up4)) {
            // 20 warps per CTA. The last CTA has only four live warps.
            if(p.gridDim.x!=52 || p.blockDim.x!=640) {
                std::fprintf(stderr,"unexpected HC Up launch %u x %u\n",p.gridDim.x,p.blockDim.x);
                std::exit(10);
            }
            ++up;
        }
    }
    check(cudaGraphDestroy(g));
    int expected=m==4 && inject;
    int pair=expected;
    if(down!=1-pair || fused!=pair || up!=expected || count!=size_t(3-pair)) {
        std::fprintf(stderr,"HC m=%d inject=%d route=%d down=%d merged=%d up4=%d\n",
                     m,int(inject),int(route),down,fused,up);
        std::exit(6);
    }
}

// A half-warp must cover 128 consecutive BF16 weights from one
// channel. Check the whole K dimension for gaps and duplicate reads.
static void pair_loads() {
    bool seen[2*8192/8]={};
    for(int i=0;i<4;i++) for(int t=0;t<512;t++) {
        int off=hc80::pair_weight(t)+i*128;
        int expected=t%32/16*8192+t/32*512+i*128+t%16*8;
        if(off!=expected || seen[off/8]) std::exit(8);
        seen[off/8]=true;
    }
    for(bool v:seen) if(!v) std::exit(9);
}

// Per-row FP8 consumes both the unrounded activation and its BF16 copy.
// Compare both, plus the resulting FP8 bytes, row scales, side and taps.
static void row_chain(Device& d,const Weights& w,State a,State b,float *input) {
    auto s=d.stream;
    auto cfg=hopper::H20Verify::select(nullptr,78,false,0,true);
    int8_t *qa=d.alloc<int8_t>(4*2048),*qb=d.alloc<int8_t>(4*2048);
    float *xa=d.alloc<float>(4),*xb=d.alloc<float>(4);
    for(int m:{1,4}) for(bool inject:{false,true}) for(int width:{64,128,640}) {
        auto run=[&]{
            auto proj=[&](State z,bool fast,int8_t *q,float *scale) {
                auto *add=inject?w.inject:nullptr;
                if(!a100_mix(s,input,w.norm,w.down,w.up,add,z.aux,nullptr,z.qkv,z.inj,z.raw,m,z.packed,
                             nullptr,{},fast && cfg.row,fast && cfg.link_mix(m,inject)))std::exit(23);
                if(fast) check(hc80::linked_side(s,z.raw,z.packed+256*m,w.side,z.side,q,scale,z.tap+2048,m,width));
                else hc80::project_quant(s,z.raw,z.packed+256*m,w.side,z.side,q,scale,z.tap+2048,m,width);
            };
            proj(a,false,qa,xa);
            proj(b,true,qb,xb);
        };
        auto graph=capture(s,run);
        for(int seed=0;seed<9;seed++) {
            inputs<<<128,256,0,s>>>(input,4*8192,29+seed*131);
            if(!seed)run();else check(cudaGraphLaunch(graph,s));
            check(cudaStreamSynchronize(s));
            same("raw HC",a.raw,b.raw,m*2048);
            same("rounded HC",a.packed+256*m,b.packed+256*m,m*2048);
            same("FP8 activation",qa,qb,m*2048);
            same("FP8 scale",xa,xb,m);
            same("side projection",a.side,b.side,m*width);
            if(inject)same("injection",a.inj,b.inj,m*4);
            for(int i=0;i<m;i++)same("tap",a.tap+2048+i*10240,b.tap+2048+i*10240,2048);
        }
        check(cudaGraphExecDestroy(graph));
    }
    std::puts("PASS row FP8 HC, activation, scale, projection, injection and taps");
}

static void row_route(Device& d,const Weights& w,State a,State b,float *input) {
    auto s=d.stream;
    auto *scratch=d.alloc<int8_t>(hopper::experts::bytes(4));
    auto *qa=d.alloc<int8_t>(8192),*qb=d.alloc<int8_t>(8192);
    auto *sa=d.alloc<float>(40),*sb=d.alloc<float>(40);
    auto *ids=d.alloc<int>(32);
    auto *zeros=d.alloc<BF>(256*2048);
    check(cudaMemset(zeros,0,256*2048*sizeof(BF)));
    for(int m:{1,4}) for(auto *router_w:{zeros,w.side}) {
        auto ws=hopper::experts::layout(scratch,m);
        auto run=[&]{
            auto mix=[&](State z,int *ready) {
                if(!a100_mix(s,input,w.norm,w.down,w.up,w.inject,z.aux,nullptr,z.qkv,z.inj,
                             z.raw,m,z.packed,nullptr,{},true,m==4 || ready,nullptr,ready))std::exit(25);
            };
            mix(a,nullptr);
            hc80::run<2048,16>(s,a.packed+m*256,router_w,a.side,m,256);
            router<<<a100_route_grid(m),256,0,s>>>(a.side,ids,sa,a.raw,w.w,sa+8*m,qa,sa+9*m);
            mix(b,&ws.tiles[0].x);
            check(hopper::route_rows(s,b.packed+m*256,router_w,b.side,ws,b.raw,w.w,sb+8*m,sb,qb,sb+9*m));
        };
        auto graph=capture(s,run);
        for(int seed=0;seed<20;seed++) {
            inputs<<<128,256,0,s>>>(input,4*8192,841+seed*383);
            check(cudaMemsetAsync(sb,0xa5,40*sizeof(float),s));
            check(cudaMemsetAsync(ws.tiles,0xa5,(8*m+1)*sizeof(int4),s));
            if(!seed)run();else check(cudaGraphLaunch(graph,s));
            check(cudaStreamSynchronize(s));
            same("row router logits",a.side,b.side,m*256);
            same("row route scores, gate, scales",sa,sb,m*10);
            same("row route input",qa,qb,m*2048);
            if(m==1) same("direct IDs",ids,ws.sorted,8);
            else {
                int ranks[32],expected[32];
                int4 tiles[33];
                check(cudaMemcpy(tiles,ws.tiles,sizeof(tiles),cudaMemcpyDeviceToHost));
                check(cudaMemcpy(ranks,ws.sorted,sizeof(ranks),cudaMemcpyDeviceToHost));
                check(cudaMemcpy(expected,ids,sizeof(expected),cudaMemcpyDeviceToHost));
                bool seen[32]{},expert[256]{};
                if(tiles[0].x<8 || tiles[0].x>32)std::exit(26);
                int at=0;
                for(int i=1;i<=tiles[0].x;i++) {
                    auto tile=tiles[i];
                    if(tile.x<0 || tile.x>=256 || expert[tile.x] || tile.y!=at ||
                       tile.z<1 || tile.z>4 || at+tile.z>32) std::exit(27);
                    expert[tile.x]=true;
                    for(int j=0;j<tile.z;j++) {
                        int r=ranks[at++];
                        if(r<0 || r>=32 || seen[r] || expected[r]!=tile.x)std::exit(28);
                        seen[r]=true;
                    }
                }
                if(at!=32)std::exit(29);
            }
        }
        check(cudaGraphExecDestroy(graph));
    }
    std::puts("PASS row router FP32 Top-8, ties, shared gate, input, direct and grouped ranks");
}

static void single_pair(Device &d,const Weights &w,State a,State b,float *input) {
    auto s=d.stream;
    for(bool route:{false,true}) {
        auto run=[&]{
            for(auto z:{a,b})
                hc80::norm<false><<<4,512,0,s>>>(input,w.norm,z.aux,z.packed,nullptr,nullptr);
            hc80::single(s,w.down,w.up,w.inject,a.aux,a.qkv,a.inj,a.raw,a.packed,route?a.ready:nullptr);
            tap_ref<<<dim3(8,1),256,0,s>>>(a.raw,a.tap);
            hc80::verify_links(s,w.down,w.up,w.inject,b.aux,b.qkv,b.inj,b.raw,1,b.packed,
                               route?nullptr:b.tap,route?b.ready:nullptr);
        };
        auto graph=capture(s,run);
        for(int i=0;i<64;i++){
            inputs<<<32,256,0,s>>>(input,8192,i*1234+79);
            check(cudaMemsetAsync(b.raw,0xa5,(2048+16)*sizeof(float),s));
            check(cudaMemsetAsync(b.ready,0xee,sizeof(int),s));
            if(i%8)check(cudaGraphLaunch(graph,s));else run();
            check(cudaStreamSynchronize(s));
            same("single HC raw",a.raw,b.raw,2048);
            same("single HC packed",a.packed+256,b.packed+256,2048);
            if(!route) same("single HC tap",a.tap,b.tap,2048);
            same("single HC gates",a.inj,b.inj,4);
            unsigned guard[16];
            check(cudaMemcpy(guard,b.raw+2048,sizeof(guard),cudaMemcpyDeviceToHost));
            for(auto v:guard)if(v!=0xa5a5a5a5u)std::exit(30);
            unsigned ready;
            check(cudaMemcpy(&ready,b.ready,sizeof(ready),cudaMemcpyDeviceToHost));
            if(ready!=(route?0:0xeeeeeeeeu))std::exit(31);
        }
        check(cudaGraphExecDestroy(graph));
    }
    std::puts("PASS single HC 128 exact activations, gates, bounds, router handoff and replays");
}

int main() {
    pair_loads();
    Device d;
    check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    auto s=d.stream;
    State ref(d),got(d);
    auto *in=d.alloc<float>(4*8192);
    Weights w(d,71);
    check(cudaStreamSynchronize(s));
    single_pair(d,w,ref,got,in);
    row_chain(d,w,ref,got,in);
    row_route(d,w,ref,got,in);
    for(int m:{2,3,4}) for(bool inject:{false,true}) for(bool route:{false,true})
        check_links(s,w,got,m,inject,route);
    // A fused down projection keeps the low channels in the dead QKV
    // scratch until Up consumes them. Check that buffer before reuse.
    for(bool route:{false,true}) {
        auto run=[&]{
            for(auto z:{ref,got})
                hc80::norm<false><<<dim3(4,4),512,0,s>>>(in,w.norm,z.aux,z.packed,nullptr,nullptr);
            hc80::apply<false>(s,w.down,w.up,w.inject,ref.aux,ref.qkv,ref.inj,ref.raw,4,ref.packed);
            hc80::verify_links(s,w.down,w.up,w.inject,got.aux,got.qkv,got.inj,got.raw,4,
                               got.packed,nullptr,route?got.ready:nullptr);
        };
        auto graph=capture(s,run);
        for(int seed=0;seed<8;seed++) {
            inputs<<<128,256,0,s>>>(in,4*8192,11+seed*317);
            check(cudaMemsetAsync(got.qkv,0,(12288*4+64)*sizeof(float),s));
            if(!seed)run();
            else check(cudaGraphLaunch(graph,s));
            check(cudaStreamSynchronize(s));
            same("low",ref.packed,reinterpret_cast<BF*>(got.qkv),4*256);
            same("gates",ref.inj,got.inj,16);
            same("FP32 mix",ref.raw,got.raw,4*2048);
            same("BF16 mix",ref.packed+1024,got.packed+1024,4*2048);
            std::vector<float> tail(12288*4+64-512);
            check(cudaMemcpy(tail.data(),got.qkv+512,tail.size()*sizeof(float),cudaMemcpyDeviceToHost));
            for(float v:tail) if(v!=0.f) std::exit(7);
        }
        check(cudaGraphExecDestroy(graph));
    }
    for(int m:{4,2,3}) for(int width:{0,64,128,640}) {
        for(bool save:{false,true}) {
            ref.reset(0);got.reset(0);
            check(cudaDeviceSynchronize());
            auto run=[&]{
                chain(s,w,ref,in,m,width,save,false);
                chain(s,w,got,in,m,width,save,true);
            };
            auto e=capture(s,run);
            for(int seed:{1,2,3,4}) {
                inputs<<<128,256,0,s>>>(in,m*8192,seed*8192+313);
                if(seed==1) run();
                else check(cudaGraphLaunch(e,s));
                check(cudaStreamSynchronize(s));
                int ready;
                check(cudaMemcpy(&ready,got.ready,sizeof(int),cudaMemcpyDeviceToHost));
                if(unsigned(ready)!=(width?0xababababu:0u)) return 2;
                // Beyond the live result the two layouts may leave different
                // HC intermediates. Both allocations end in the same guard.
                int live=width?(width==64?12288:9216):256;
                same("QKV or router",ref.qkv,got.qkv,live*m);
                same("guard",ref.qkv+12288*4,got.qkv+12288*4,64);
                same("side",ref.side,got.side,640*4+64);
                same("inj",ref.inj,got.inj,4*m);
                same("HC FP32",ref.raw,got.raw,2048*m);
                same("HC Up tail",ref.raw+2048*4,got.raw+2048*4,64);
                same("HC BF16",ref.packed+256*m,got.packed+256*m,2048*m);
                if(!width) same("shared SwiGLU",ref.packed+m*2304,got.packed+m*2304,m*512);
                same("tap",ref.tap,got.tap,10240*4);
            }
            check(cudaGraphExecDestroy(e));
        }
        std::printf("PASS m=%d width=%d taps off/on, eager + 3 replays\n",m,width);
    }
}
