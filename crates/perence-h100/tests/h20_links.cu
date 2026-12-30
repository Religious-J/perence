#define PERENCE_HOPPER
#include "check.cuh"
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/hyper.cuh"
#include <cstring>
#include <memory>

namespace {
constexpr int layers=16,dim=8192,proj=2048,tile=dim*256;
constexpr int maximum=9;
using Red=hopper::experts::Reduction;

__global__ void seed_weights(BF *p,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        unsigned u=(unsigned(i)+97u)*0x7feb352du;
        u=(u^(u>>16))*0x846ca68bu;
        p[i]=BF(float(int(u>>16)-32768)*0x1p-20f);
    }
}

struct Params {
    // Sixteen independent layers supply 128 MiB of down/up projection weights.
    Buffer<BF> weights{layers*(2*tile+5*dim)};
    Buffer<float> residual{layers*maximum*dim},previous{layers*maximum*proj};
    Buffer<float> terms{maximum*9*proj},scores{maximum*8},gate{maximum};
    Params() {
        for(size_t i=0;i<residual.n;i++) residual[i]=sample(i+15);
        for(size_t i=0;i<previous.n;i++) previous[i]=sample(i+5)*.125f;
        for(size_t i=0;i<terms.n;i++) terms[i]=sample(i+39)*.125f;
        for(size_t i=0;i<scores.n;i++) scores[i]=(1+i%8)/36.f;
        for(size_t i=0;i<gate.n;i++) gate[i]=sample(i+911);
        seed_weights<<<weights.n/256,256>>>(weights.p,int(weights.n));
        check_cuda(cudaDeviceSynchronize());
    }
};

struct State {
    Buffer<float> residual,aux,buf,inj,y;
    Buffer<BF> packed;
    State(int m):residual(layers*m*dim),aux(residual.n),buf(layers*m*16*264),
        inj(layers*m*4),y(layers*m*proj),packed(residual.n) {}
    void reset(cudaStream_t s,Params &p) {
        check_cuda(cudaMemcpyAsync(residual.p,p.residual.p,residual.n*sizeof(float),cudaMemcpyDeviceToDevice,s));
        check_cuda(cudaMemsetAsync(inj.p,0,inj.n*sizeof(float),s));
        check_cuda(cudaMemsetAsync(buf.p,0xff,buf.n*sizeof(float),s));
        check_cuda(cudaMemsetAsync(y.p,0xff,y.n*sizeof(float),s));
    }
    void compare(const State &ref,const char *name,int m,int mode) {
        auto check=[&](const auto &a,const auto &b,const char *field) {
            if(std::memcmp(a.p,b.p,a.n*sizeof(*a.p))) {
                std::fprintf(stderr,"%s mismatch %s m=%d mode=%d\n",name,field,m,mode);
                std::exit(4);
            }
        };
        check(residual,ref.residual,"residual"); check(aux,ref.aux,"norm");
        check(buf,ref.buf,"down partials"); check(inj,ref.inj,"injection");
        check(packed,ref.packed,"packed"); check(y,ref.y,"output");
        for(size_t i=0;i<y.n;i++) if(!std::isfinite(y[i])) std::exit(5);
    }
};

// The baseline directly launches the original down kernel, even when the
// new dispatch is available. Compare the full dependency chain on both sides.
void chain(cudaStream_t s,int m,int mode,Params &p,State &v,bool dispatch) {
    for(int layer=0;layer<layers;layer++) {
        int b=layer*m;
        const BF *down=p.weights.p+layer*(2*tile+5*dim);
        const BF *up=down+tile,*norm=up+tile;
        const BF *inj=mode?norm+dim:nullptr;
        BF *packed=v.packed.p+b*dim;
        float *res=v.residual.p+b*dim,*aux=v.aux.p+b*dim,*out=v.y.p+b*proj;
        float *partial=v.buf.p+b*16*264,*raw=v.inj.p+b*4;
        if(!mode) hc80::norm<false><<<dim3(4,m),512,0,s>>>(res,norm,aux,packed,nullptr,nullptr);
        if(mode==1) hc80::norm<true><<<dim3(4,m),512,0,s>>>(res,norm,aux,packed,p.previous.p+b*proj,raw);
        if(mode==2) {
            Red expert{reinterpret_cast<const float4*>(p.terms.p),p.scores.p,p.gate.p};
            hc80::norm<true,false,1><<<dim3(4,m),512,0,s>>>(res,norm,aux,packed,nullptr,raw,expert);
        }
        if(m>8) {
            hc80::apply<true>(s,down,up,inj,aux,partial,raw,out,m,packed);
            continue;
        }
        if(dispatch) {
            hc80::apply<false>(s,down,up,inj,aux,partial,raw,out,m,packed);
            continue;
        }
        check_cuda(hopper::dependent(s,dim3(inj?33:32,16),128,0,hc80::down<false>,packed,down,inj,partial,m));
        if(m==1) {
            hc80::up<false,true,true><<<256,256,0,s>>>(aux,nullptr,up,out,m,packed+256*m,partial,inj?raw:nullptr);
        } else {
            check_cuda(hopper::dependent(s,dim3(inj?5:4,m),64,0,hc80::join,partial,packed,inj?raw:nullptr));
            check_cuda(hopper::dependent(s,256,256,0,hc80::up<false,false,true>,aux,packed,up,out,m,
                        packed+256*m,static_cast<const float*>(nullptr),static_cast<float*>(nullptr)));
        }
    }
}

struct Run {
    const char *name;
    cudaGraphExec_t plan{};
    cudaStream_t s;
    State &v;
    std::vector<double> samples;
    int prefetched=0;
    Run(const char *label,cudaStream_t stream,State &state,Params &params,int m,int mode,bool dispatch)
        :name(label),s(stream),v(state) {
        cudaGraph_t graph;
        check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        chain(s,m,mode,params,v,dispatch);
        check_cuda(cudaStreamEndCapture(s,&graph));
        size_t count=0;
        check_cuda(cudaGraphGetNodes(graph,nullptr,&count));
        std::vector<cudaGraphNode_t> nodes(count);
        check_cuda(cudaGraphGetNodes(graph,nodes.data(),&count));
        int downs=0;
        for(auto node:nodes) {
            cudaGraphNodeType type;
            check_cuda(cudaGraphNodeGetType(node,&type));
            if(type!=cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeParams args{};
            check_cuda(cudaGraphKernelNodeGetParams(node,&args));
            if(args.gridDim.x!=unsigned(mode?33:32) || args.gridDim.y!=16) continue;
            if(args.blockDim.x!=128) std::exit(6);
            cudaFuncAttributes info{};
            check_cuda(cudaFuncGetAttributes(&info,args.func));
            if(!downs && m==1 && mode==0 && std::strcmp(name,"dispatch")!=0) {
                int blocks=0;
                check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,args.func,128,0));
                std::printf("%s regs=%d local=%zu shared=%zu blocks_per_sm=%d\n",
                    name,info.numRegs,info.localSizeBytes,info.sharedSizeBytes,blocks);
            }
            if(info.localSizeBytes) std::exit(7);
            prefetched+=info.sharedSizeBytes>=8192;
            ++downs;
        }
        if(downs!=layers) std::exit(8);
        check_cuda(cudaGraphInstantiate(&plan,graph,0));
        check_cuda(cudaGraphDestroy(graph));
    }
    ~Run() {cudaGraphExecDestroy(plan);}
    void exec() {check_cuda(cudaGraphLaunch(plan,s));}
    void measure(Params &p) {
        v.reset(s,p);
        cudaEvent_t a,b;
        check_cuda(cudaEventCreate(&a)); check_cuda(cudaEventCreate(&b));
        for(int j=0;j<4;j++) exec();
        check_cuda(cudaEventRecord(a,s));
        constexpr int count=24;
        for(int j=0;j<count;j++) exec();
        check_cuda(cudaEventRecord(b,s)); check_cuda(cudaEventSynchronize(b));
        float ms=0;
        check_cuda(cudaEventElapsedTime(&ms,a,b));
        check_cuda(cudaEventDestroy(a)); check_cuda(cudaEventDestroy(b));
        samples.push_back(ms*1e3/(layers*count));
    }
};

int trial(cudaStream_t s,Params &p,int m,int mode,bool h20,bool bench) {
    State ref(m),cur(m);
    Run a("original",s,ref,p,m,mode,false),b("selected",s,cur,p,m,mode,true);
    int expected=h20 && m<=8?layers:0;
    if(a.prefetched || b.prefetched!=expected)
        std::fprintf(stderr,"m=%d mode=%d expected=%d got=%d\n",m,mode,expected,b.prefetched);
    // A direct launch followed by two replays with updated residuals and injections.
    ref.reset(s,p); cur.reset(s,p);
    chain(s,m,mode,p,ref,false);
    chain(s,m,mode,p,cur,true);
    check_cuda(cudaStreamSynchronize(s));
    cur.compare(ref,"direct",m,mode);
    for(int i=0;i<2;i++) {
        a.exec(); b.exec();
        check_cuda(cudaStreamSynchronize(s));
        cur.compare(ref,"replay",m,mode);
    }
    std::printf("PASS exact m=%d mode=%d prefetched=%d",m,mode,b.prefetched);
    if(bench && m<=8) {
        // Timing uses the same physical allocations, after the independent checks.
        Run candidate("dispatch",s,ref,p,m,mode,true);
        for(int i=0;i<8;i++) {
            if(i&1) candidate.measure(p);
            a.measure(p);
            if(!(i&1)) candidate.measure(p);
        }
        for(Run *run:{&a,&candidate}) {
            auto &v=run->samples;
            std::sort(v.begin(),v.end());
            std::printf(" %s_us=%.3f",run->name,(v[3]+v[4])*.5);
        }
    }
    std::puts("");
    std::fflush(stdout);
    return a.prefetched || b.prefetched!=expected;
}
}

int main(int argc,char **argv) {
    cudaDeviceProp props{};
    check_cuda(cudaGetDeviceProperties(&props,0));
    bool h20=props.major==9 && props.minor==0 && props.multiProcessorCount==78
             && std::strcmp(props.name,"NVIDIA H20-3e")==0;
#if __has_include("../kernels/h20_down.cuh")
    cudaDeviceProp fake{};
    fake.major=9; fake.minor=0; fake.multiProcessorCount=78;
    std::strcpy(fake.name,"NVIDIA H20-3e");
    for(int m=0;m<=9;m++)
        if(hopper::link_prefetch_allowed(fake,m)!=(m>=1 && m<=8)) std::exit(10);
    for(auto field:{&fake.major,&fake.minor,&fake.multiProcessorCount}) {
        ++*field;
        if(hopper::link_prefetch_allowed(fake,4)) std::exit(11);
        --*field;
    }
    std::strcpy(fake.name,"NVIDIA H20");
    if(hopper::link_prefetch_allowed(fake,4)) std::exit(12);
#endif
    cudaStream_t s;
    check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Params params;
    int errors=0;
    for(int m=1;m<=9;m++)
        for(int mode:{0,1,2})
            errors+=trial(s,params,m,mode,h20,argc>1 && std::strcmp(argv[1],"bench")==0);
    check_cuda(cudaStreamDestroy(s));
    std::printf("27 exact cases, dispatch errors=%d\n",errors);
    return errors?9:0;
}
