// Exercise the production router, shared expert, routed tiles and both
// immediate and deferred reductions on either side of every dispatch boundary.
#include "../kernels/engine.cu"
#include <cstdio>

namespace {
constexpr int Max=6656;
namespace ex=hopper::experts;

template<class T>
__global__ void fill_batch(T *data,int size,unsigned seed) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size)return;
    unsigned z=(i+seed)*0x7feb352du;
    z=(z^(z>>16))*0x846ca68bu;
    int v=int((z^(z>>16))%127)-63;
    if constexpr(std::is_same_v<T,int8_t>)data[i]=int8_t(v<0?(128-v):v);
    else data[i]=T(v*(1.f/2048));
}

__global__ void fill_scales(float *s) {
    int i=blockIdx.x*256+threadIdx.x;
    s[i]=float(8+(i*7)%29)*(1.f/512);
}

__global__ void finite_batch(const float *y,int *first) {
    int i=blockIdx.x*256+threadIdx.x;
    if(!isfinite(y[i]))atomicMin(first,i);
}

__global__ void close_logits(float *x) {
    int v=threadIdx.x;
    float p=1.f+float((v+blockIdx.x)%256)/131072.f;
    x[blockIdx.x*256+v]=blockIdx.x%3==0?p:blockIdx.x%3==1?-p:(v%2?0.f:-0.f);
}

// Include halfway cases, non-BF16 inputs and both signs of zero before
// projecting the same rounded input on the two streams.
__global__ void perturb_gate(float *x) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i%67==0)x[i]=(i&1)?-0.f:0.f;
    else if(i%11==0)x[i]*=1.01171875f;
    else x[i]+=float(i%41-20)/119713.f;
}

__global__ void compare_batch(const unsigned *ref,const unsigned *got,int n,int *first) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n && ref[i]!=got[i])atomicMin(first,i);
}

__global__ void compare_routed(const float *reference,const BF *terms,int *first) {
    int i=blockIdx.x*256+threadIdx.x;
    if(__float_as_uint(reference[i])!=__float_as_uint(float(terms[i])))atomicMin(first,i);
}

__global__ void compare_shared(const unsigned *reference,const BF *terms,int *first) {
    int i=blockIdx.x*256+threadIdx.x;
    if(__bfloat16_as_ushort(BF(__uint_as_float(reference[i])))!=__bfloat16_as_ushort(terms[i]))
        atomicMin(first,i);
}

// Exercise inexact FP32 sums across several exponents. A BF16 split-K
// partial or changed dot-product order can affect final rounding.
__global__ void spread_shared(BF *w,unsigned seed) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned u=(i+seed)*0x7feb352du;
    u=(u^(u>>16))*0x846ca68bu;
    unsigned bits=(u&0x807f)|((114+((u>>16)%9))<<7);
    w[i]=__ushort_as_bfloat16(static_cast<unsigned short>(bits));
}

// Atomic scatter can permute the tokens within one expert. Compare each
// quantized activation and all four FP32 scales in the original Top-8 order.
__global__ void order_mid(ex::Workspace ws,unsigned *dst,int *seen) {
    int i=blockIdx.x,t=threadIdx.x;
    int j=ws.sorted[i];
    if(j<0 || j>=ws.m*8) {
        if(!t)atomicExch(seen+ws.m*8,1);
        return;
    }
    if(!t && atomicExch(seen+j,1))atomicExch(seen+ws.m*8,1);
    dst[j*132+t]=reinterpret_cast<const unsigned*>(ws.hq)[i*128+t];
    if(t<4)dst[j*132+128+t]=__float_as_uint(ws.hs[i*4+t]);
}

struct Fixture {
    Engine engine{};
    Layer layer{};

    template<class T> T *values(int n,unsigned seed) {
        T *out=engine.alloc<T>(n);
        fill_batch<<<(n+255)/256,256,0,engine.stream>>>(out,n,seed);
        return out;
    }

    Fixture() {
        auto &d=engine;
        d.init_math();
        d.shared_schedule.configure("down");
        d.h20=hopper::H20Verify::select(nullptr,78,true,130101);
        d.x=d.alloc<float>(Max*2048);
        d.bf_input=d.alloc<BF>(Max*10240);
        d.buf=d.alloc<float>(Max*12288);
        d.low=d.alloc<float>(Max*256);
        d.y=d.alloc<float>(Max*2048);
        d.ab=d.alloc<float>(Max*64);
        d.ids=d.alloc<int>(Max*8);
        d.routing=d.alloc<float>(Max*8);
        d.xq=d.alloc<int8_t>(Max*2048);
        d.xs=d.alloc<float>(Max);
        d.workspace=d.alloc<unsigned char>(ex::bytes(Max)+256);
        layer.router=values<BF>(256*2048,89);
        layer.shared=values<BF>(2048,712);
        auto *gu=d.alloc<BF>(1024*2048);
        auto *down=d.alloc<BF>(2048*512);
        spread_shared<<<8192,256,0,d.stream>>>(gu,101);
        spread_shared<<<4096,256,0,d.stream>>>(down,312);
        layer.shared_gu.bf16=gu;
        layer.shared_down.bf16=down;
        layer.gu.block128=layer.down.block128=true;
        layer.gu.w=values<int8_t>(256*1024*2048,311);
        layer.down.w=values<int8_t>(256*2048*512,548);
        auto gs=d.alloc<float>(256*8*16);
        auto ds=d.alloc<float>(256*16*4);
        fill_scales<<<128,256,0,d.stream>>>(gs);
        fill_scales<<<64,256,0,d.stream>>>(ds);
        layer.gu.scale=gs;
        layer.down.scale=ds;
        check(cudaStreamSynchronize(d.stream));
    }

    void reset(int m,int seed) {
        auto &d=engine;
        fill_batch<<<m*8,256,0,d.stream>>>(d.x,m*2048,seed);
        perturb_gate<<<m*8,256,0,d.stream>>>(d.x);
        check(cudaMemsetAsync(d.bf_input,0xff,m*10240*sizeof(BF),d.stream));
        to_bf16<<<m*2,256,0,d.stream>>>(d.x,d.bf_input+m*256,m*2048);
        check(cudaMemsetAsync(d.workspace,0xff,ex::bytes(m)+256,d.stream));
    }

    void run(int m,bool defer) {
        auto &d=engine;
        ex::Reduction pending{};
        d.moe(layer,m,defer?&pending:nullptr);
        if(defer) {
            if(pending.packed_down!=(m>192 && d.shared_batch.use(m)))std::exit(13);
            ex::reduce<<<m*2,256,0,d.stream>>>(pending,reinterpret_cast<float4*>(d.y),m);
        }
    }
};

} // namespace

int main() {
    Fixture f;
    auto &d=f.engine;
    auto &side=d.shared_batch;
    side.init(d,false,"1");
    if(side.use(33) || side.use(2176))return 3;
    side.init(d,true,"0");
    if(side.use(33) || side.use(2176))return 5;
    side.init(d,true,"1");
    for(int m=1;m<=Max;m++)
        if(side.after_route(m)!=(m>=40 && m<=256))return 25;
    if(side.use(32) || !side.use(33) || !side.use(2176))return 4;
    auto expect_scale=d.alloc<float>(Max*16);
    auto expect_gate=d.alloc<float>(Max);
    int *first=d.alloc<int>(1);
    // Every group ties after BF16 rounding, even on rows where the raw
    // FP32 ranking would favor the largest ID. Fold signed zeros, too.
    for(int m:{33,128,257,2176}) {
        f.reset(m,117);
        auto ws=ex::layout(d.workspace,m,true,true);
        close_logits<<<m,256,0,d.stream>>>(d.low);
        router<<<m,256,0,d.stream>>>(d.low,d.ids,d.routing,d.x,f.layer.shared,expect_gate,nullptr,nullptr);
        ex::quant_input128<<<dim3(4,m),128,0,d.stream>>>(reinterpret_cast<const float4*>(d.x),
            reinterpret_cast<int*>(d.xq),expect_scale,true);
        hopper::route_packed<<<m+(m+7)/8,256,0,d.stream>>>(
            d.low,d.routing,d.bf_input+256*m,f.layer.shared,d.ab,ws,d.ids);
        auto equal=[&](const void *ref,const void *actual,int words) {
            int mismatch;
            check(cudaMemsetAsync(first,0x7f,4,d.stream));
            compare_batch<<<(words+255)/256,256,0,d.stream>>>(static_cast<const unsigned*>(ref),
                static_cast<const unsigned*>(actual),words,first);
            check(cudaMemcpyAsync(&mismatch,first,4,cudaMemcpyDeviceToHost,d.stream));
            check(cudaStreamSynchronize(d.stream));
            return mismatch>=words;
        };
        if(!equal(expect_gate,d.ab,m) || !equal(expect_scale,ex::routed_scales(ws),m*16)
            || !equal(d.xq,ex::routed_input(ws),m*512))return 9;
        // Compare the packed BF16 reader with the original FP32 reader,
        // including the scale and FP8 tie cases from perturb_gate.
        ex::quant_mid_bf16<<<m*4,128,0,d.stream>>>(d.bf_input+m*256,
            reinterpret_cast<int*>(ws.hq),ws.hs);
        if(!equal(expect_scale,ws.hs,m*16) || !equal(d.xq,ws.hq,m*512))return 15;
        std::vector<int> ids(m*8);
        std::vector<float> scores(m*8);
        check(cudaMemcpyAsync(ids.data(),d.ids,m*8*sizeof(int),cudaMemcpyDeviceToHost,d.stream));
        check(cudaMemcpyAsync(scores.data(),d.routing,m*8*sizeof(float),cudaMemcpyDeviceToHost,d.stream));
        check(cudaStreamSynchronize(d.stream));
        for(int j=0;j<m*8;j++)if(ids[j]!=j%8 || scores[j]!=.125f)return 6;
    }
    auto ref=d.alloc<unsigned>(Max*(4096+17+256+8*132)+64);
    auto reference=d.alloc<float>(Max*8*2048);
    auto mid=d.alloc<unsigned>(Max*8*132);
    auto seen=d.alloc<int>(Max*8+1);
    for(int m:{33,39,40,41,64,96,128,129,177,191,192,193,196,208,224,240,248,252,255,256,257,320,384,448,511,512,513,528,768,896,1024,1025,1088,1152,1536,2048,2112,2156,2176,2288,2304,3104,4096,4352,6656}) {
        auto compare=[&](bool save) {
            auto ws=ex::layout(d.workspace,m,true,true);
            auto cursor=ref;
            auto region=[&](const void *src,int n,const char *label) {
                if(save)check(cudaMemcpyAsync(cursor,src,size_t(n)*4,cudaMemcpyDeviceToDevice,d.stream));
                else {
                    int mismatch;
                    check(cudaMemsetAsync(first,0x7f,4,d.stream));
                    compare_batch<<<(n+255)/256,256,0,d.stream>>>(cursor,static_cast<const unsigned*>(src),n,first);
                    check(cudaMemcpyAsync(&mismatch,first,4,cudaMemcpyDeviceToHost,d.stream));
                    check(cudaStreamSynchronize(d.stream));
                    if(mismatch<n) {
                        std::fprintf(stderr,"m=%d %s mismatch at %d\n",m,label,mismatch);
                        std::exit(1);
                    }
                }
                cursor+=n;
            };
            region(d.ids,8*m,"Top-8");
            region(d.routing,8*m,"scores");
            region(d.ab,m,"shared gate");
            if(m>192) {
                int invalid;
                check(cudaMemsetAsync(seen,0,(m*8+1)*sizeof(int),d.stream));
                order_mid<<<m*8,128,0,d.stream>>>(ws,mid,seen);
                check(cudaMemcpyAsync(&invalid,seen+m*8,4,cudaMemcpyDeviceToHost,d.stream));
                check(cudaStreamSynchronize(d.stream));
                if(invalid)std::exit(18);
                region(mid,m*8*132,"routed FP8 SwiGLU and FP32 scales");
            }
            region(d.bf_input+(save?0:(256+2048)*m),m*256,"shared SwiGLU");
            if(!save && m>192) {
                int mismatch;
                check(cudaMemsetAsync(first,0x7f,4,d.stream));
                auto shared=reinterpret_cast<const BF*>(ws.terms)+m*8*2048;
                compare_shared<<<m*8,256,0,d.stream>>>(cursor,shared,first);
                check(cudaMemcpyAsync(&mismatch,first,4,cudaMemcpyDeviceToHost,d.stream));
                check(cudaStreamSynchronize(d.stream));
                if(mismatch<m*2048){
                    std::fprintf(stderr,"m=%d shared down mismatch at %d\n",m,mismatch);
                    std::exit(12);
                }
                cursor+=m*2048;
            } else region(ws.terms+m*8*2048,m*2048,"shared down");
            if(m>192) {
                int n=m*8*2048;
                if(save)check(cudaMemcpyAsync(reference,ws.terms,n*sizeof(float),cudaMemcpyDeviceToDevice,d.stream));
                else {
                    int mismatch;
                    check(cudaMemsetAsync(first,0x7f,4,d.stream));
                    compare_routed<<<n/256,256,0,d.stream>>>(reference,reinterpret_cast<const BF*>(ws.terms),first);
                    check(cudaMemcpyAsync(&mismatch,first,4,cudaMemcpyDeviceToHost,d.stream));
                    check(cudaStreamSynchronize(d.stream));
                    if(mismatch<n) {
                        std::fprintf(stderr,"m=%d routed down mismatch at %d\n",m,mismatch);
                        std::exit(11);
                    }
                }
            }
            region(d.y,m*2048,"reduce");
            check(cudaMemsetAsync(first,0x7f,4,d.stream));
            finite_batch<<<m*8,256,0,d.stream>>>(d.y,first);
            int invalid;
            check(cudaMemcpyAsync(&invalid,first,4,cudaMemcpyDeviceToHost,d.stream));
            check(cudaStreamSynchronize(d.stream));
            if(invalid<m*2048)std::exit(8);
            region(static_cast<unsigned char*>(d.workspace)+ex::bytes(m),64,"canary");
        };
        for(bool deferred:{false,true}) {
            f.reset(m,77);
            side.enabled=true;
            f.run(m,deferred);
            check(cudaStreamSynchronize(d.stream));
            cudaGraph_t capture{};
            cudaGraphExec_t replay{};
            check(cudaStreamBeginCapture(d.stream,cudaStreamCaptureModeThreadLocal));
            f.run(m,deferred);
            check(cudaStreamEndCapture(d.stream,&capture));
            check(cudaGraphInstantiate(&replay,capture,0));
            check(cudaGraphDestroy(capture));
            for(int seed:{37,91}) {
                f.reset(m,seed);
                side.enabled=false;
                f.run(m,deferred);
                compare(true);
                f.reset(m,seed);
                side.enabled=true;
                f.run(m,deferred);
                compare(false);
                f.reset(m,seed);
                check(cudaGraphLaunch(replay,d.stream));
                compare(false);
            }
            check(cudaGraphExecDestroy(replay));
        }
        std::printf("PASS BF16 shared batch m=%d serial/side/graph, immediate/deferred\n",m);
    }
    return 0;
}
