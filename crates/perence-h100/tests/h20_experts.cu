#include "check.cuh"
#include "../kernels/experts.cuh"
#include <cstring>
#include <utility>

namespace ex = hopper::experts;

namespace {
constexpr int h=ex::hidden, w=ex::width, r=ex::routes, e=256;
constexpr int guard=256;

// Include non-integer E4M3 values, signed zeros and the full finite dynamic range.
// Generate on device to keep the benchmark's ~770 MiB of weights resident.
__global__ void fp8_data(int8_t *dst,int n,unsigned salt) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    unsigned a=(unsigned(i)+salt)*0x7feb352du;
    a=(a^(a>>16))*0x846ca68bu;
    a^=a>>16;
    unsigned byte=(a>>24);
    dst[i]=int8_t((byte&127)==127 ? (byte-1) : byte);
}

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t plan{};
    cudaStream_t stream;

    template<typename F> Graph(cudaStream_t s,F run):stream(s) {
        check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        run();
        check_cuda(cudaStreamEndCapture(s,&graph));
        check_cuda(cudaGraphInstantiate(&plan,graph,0));
    }
    Graph(const Graph&)=delete;
    ~Graph() { cudaGraphExecDestroy(plan); cudaGraphDestroy(graph); }
    void replay() { check_cuda(cudaGraphLaunch(plan,stream)); }
    int depth(bool report) const {
        size_t count=0;
        check_cuda(cudaGraphGetNodes(graph,nullptr,&count));
        std::vector<cudaGraphNode_t> nodes(count);
        check_cuda(cudaGraphGetNodes(graph,nodes.data(),&count));
        int result=0;
        for(auto node:nodes) {
            cudaGraphNodeType kind;
            check_cuda(cudaGraphNodeGetType(node,&kind));
            if(kind!=cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeParams p{};
            check_cuda(cudaGraphKernelNodeGetParams(node,&p));
            if(p.gridDim.x!=16 || p.gridDim.y==1) continue;
            constexpr unsigned tile=(64+8)*128;
            if(result || p.blockDim.x!=128 || p.sharedMemBytes%tile) std::exit(10);
            result=p.sharedMemBytes/tile;
            if(report) {
                int resident=0;
                cudaFuncAttributes attr{};
                check_cuda(cudaFuncGetAttributes(&attr,p.func));
                check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,p.func,128,p.sharedMemBytes));
                std::printf("GU depth=%d shared=%u registers=%d local=%zu blocks_per_SM=%d\n",
                    result,p.sharedMemBytes,attr.numRegs,attr.localSizeBytes,resident);
                if(!resident || attr.localSizeBytes) std::exit(11);
            }
        }
        if(!result) std::exit(12);
        return result;
    }
    double time(int reps) {
        cudaEvent_t a,b;
        check_cuda(cudaEventCreate(&a));
        check_cuda(cudaEventCreate(&b));
        for(int i=0;i<5;i++) replay();
        check_cuda(cudaEventRecord(a,stream));
        for(int i=0;i<reps;i++) replay();
        check_cuda(cudaEventRecord(b,stream));
        check_cuda(cudaEventSynchronize(b));
        float ms=0;
        check_cuda(cudaEventElapsedTime(&ms,a,b));
        check_cuda(cudaEventDestroy(a));
        check_cuda(cudaEventDestroy(b));
        return 1000.*ms/reps;
    }
};

template<class T> void same(const T *a,const T *b,size_t n,const char *what,int m) {
    if(std::memcmp(a,b,n*sizeof(T))==0) return;
    for(size_t j=0;j<n;j++) if(std::memcmp(a+j,b+j,sizeof(T))) {
        std::fprintf(stderr,"m=%d %s[%zu]: original %.9g got %.9g\n",
                     m,what,j,double(a[j]),double(b[j]));
        std::exit(3);
    }
}

struct Weights {
    Buffer<int8_t> gu{size_t(e+1)*2*w*h}, down{size_t(e+1)*h*w};
    Buffer<float> gs{(e+1)*2*w},ds{(e+1)*h};
    ex::Panel routed{gu.p,gs.p,down.p,ds.p};
    ex::Panel common{gu.p+e*2*w*h,gs.p+e*2*w,down.p+e*h*w,ds.p+e*h};

    Weights() {
        for(size_t j=0;j<gs.n;j++) gs[j]=.00015f*(1+j%13);
        for(size_t j=0;j<ds.n;j++) ds[j]=.00025f*(1+j%7);
        fp8_data<<<gu.n/256,256>>>(gu.p,int(gu.n),311);
        fp8_data<<<down.n/256,256>>>(down.p,int(down.n),997);
        check_cuda(cudaDeviceSynchronize());
    }
};

struct Results {
    Buffer<unsigned char> storage;
    Buffer<float> y;
    ex::Workspace ws;
    Results(int m):storage(ex::bytes(m)+guard),y(m*h),ws(ex::layout(storage.p,m)) {}
    void reset(cudaStream_t s) {
        check_cuda(cudaMemsetAsync(storage.p,0xac,storage.n,s));
        check_cuda(cudaMemsetAsync(y.p,0xff,y.n*sizeof(float),s));
    }
    void verify(Results &old,int m) {
        for(size_t i=storage.n-guard;i<storage.n;i++) if(storage[i]!=0xac) std::exit(4);
        for(size_t i=0;i<y.n;i++) if(!std::isfinite(y[i])) std::exit(5);
        same(old.y.p,y.p,m*h,"combined",m);
        same(old.ws.terms,ws.terms,m*ex::total*h,"down",m);
        // The planner uses atomicAdd. Compare quantized GU by original route ID.
        std::vector<int> inverse(m*r,-1);
        for(int i=0;i<m*r;i++) {
            int id=old.ws.sorted[i];
            if(id<0 || id>=m*r || inverse[id]!=-1) std::exit(6);
            inverse[id]=i;
        }
        for(int i=0;i<m*ex::total;i++) {
            int id=i<m*r?ws.sorted[i]:i;
            if(i<m*r && (id<0 || id>=m*r || inverse[id]<0))std::exit(7);
            int prior=i<m*r?std::exchange(inverse[id],-1):i;
            same(old.ws.hs+prior,ws.hs+i,1,"GU scale",m);
            same(old.ws.hq+prior*w,ws.hq+i*w,w,"GU FP8",m);
        }
    }
};

double median(std::vector<double> x) {
    std::sort(x.begin(),x.end());
    return x[x.size()/2];
}

bool trial(cudaStream_t s,Weights &p,int m,bool prepared,bool h20,bool bench) {
    Results old(m),cur(m);
    Buffer<int8_t> x(m*h);
    Buffer<float> xs(m),gate(m),scores(m*r);
    Buffer<int> ids(m*r);
    auto prepare=[&](Results &a) {
        if(prepared) q4_plan::plan<8><<<1,256,0,s>>>(ids.p,a.ws.sorted,a.ws.tiles,m*r);
    };
    auto original=[&] {
        constexpr int bytes=3*(64+8)*128;
        int groups=ex::capacity(m)+(m+7)/8;
        if(!prepared) q4_plan::plan<8><<<1,256,0,s>>>(ids.p,old.ws.sorted,old.ws.tiles,m*r);
        ex::grouped<true,8><<<dim3(w/32,groups),128,bytes,s>>>(x.p,xs.p,p.routed,p.common,old.ws,{});
        check_cuda(hopper::dependent(s,m*ex::total,128,0,hopper::quant_vec<1,true>,
            reinterpret_cast<float4*>(old.ws.terms),reinterpret_cast<int*>(old.ws.hq),old.ws.hs));
        check_cuda(hopper::dependent(s,dim3(h/64,groups),128,bytes,ex::grouped<false,8>,
            old.ws.hq,old.ws.hs,p.routed,p.common,old.ws,ex::Simple{}));
        ex::Reduction result{reinterpret_cast<const float4*>(old.ws.terms),scores.p,gate.p};
        ex::reduce<<<m*2,256,0,s>>>(result,reinterpret_cast<float4*>(old.y.p),m);
    };
    auto submit=[&](Results &target) {
        ex::Reduction pending{};
        check_cuda(ex::execute(s,x.p,xs.p,{ids.p,prepared},scores.p,p.routed.gu,p.routed.gs,
            p.routed.down,p.routed.ds,target.y.p,m,target.storage.p,p.common.gu,p.common.gs,
            p.common.down,p.common.ds,gate.p,prepared?&pending:nullptr));
        if(prepared) ex::reduce<<<m*2,256,0,s>>>(pending,reinterpret_cast<float4*>(target.y.p),m);
    };
    // Verify on independent buffers, then time against the identical physical
    // allocations, including the same precomputed route plan and permutation.
    auto dispatch=[&] {submit(cur);};
    Graph a(s,original),b(s,dispatch),same_address(s,[&] {submit(old);});
    const int want=h20 && m==1?5:h20 && (m==2 || m==6 || m==8)?4:3;
    const int got=b.depth(!prepared && m<=3);
    if(got!=want) std::fprintf(stderr,"m=%d prepared=%d wanted=%d got=%d\n",m,prepared,want,got);
    for(int run=0;run<3;run++) {
        for(int i=0;i<m;i++) {
            xs[i]=.0002f*(1+i%9);
            gate[i]=sample(i+run*31);
            for(int j=0;j<r;j++) {
                ids[i*r+j]=run==0?j:run==1?((i*7+j*5)%23):((i*r+j)*73+17)%256;
                scores[i*r+j]=(j+1)/36.f;
            }
        }
        fp8_data<<<m*h/256,256,0,s>>>(x.p,m*h,run*997+61);
        old.reset(s); cur.reset(s);
        prepare(old); prepare(cur);
        if(!run) { original(); dispatch(); } else { a.replay(); b.replay(); }
        check_cuda(cudaStreamSynchronize(s));
        cur.verify(old,m);
        if(bench && run && prepared) {
            std::vector<double> base,actual;
            for(int round=0;round<7;round++) {
                if(round%2) actual.push_back(same_address.time(128));
                base.push_back(a.time(128));
                if(!(round%2)) actual.push_back(same_address.time(128));
            }
            std::printf("m=%d distribution=%s original_us=%.3f selected_us=%.3f same_address=1\n",
                m,run==1?"23":"spread",median(base),median(actual));
        }
    }
    std::printf("PASS exact GU FP8, down terms and reduction m=%d prepared=%d depth=%d\n",m,prepared,got);
    std::fflush(stdout);
    return got==want;
}
}

int main(int argc,char **argv) {
    cudaDeviceProp props{};
    check_cuda(cudaGetDeviceProperties(&props,0));
    bool h20=props.major==9 && props.minor==0 && props.multiProcessorCount==78
             && std::strcmp(props.name,"NVIDIA H20-3e")==0;
#if __has_include("../kernels/h20_expert_depth.cuh")
    cudaDeviceProp fake{};
    fake.major=9; fake.minor=0; fake.multiProcessorCount=78;
    std::strcpy(fake.name,"NVIDIA H20-3e");
    constexpr int expected[10]={3,5,4,3,3,3,4,3,4,3};
    for(int m=0;m<10;m++) if(ex::gate_depth(fake,m)!=expected[m]) std::exit(13);
    for(auto field:{&fake.major,&fake.minor,&fake.multiProcessorCount}) {
        ++*field;
        for(int m=1;m<=8;m++) if(ex::gate_depth(fake,m)!=3) std::exit(14);
        --*field;
    }
    std::strcpy(fake.name,"NVIDIA H20");
    for(int m=1;m<=8;m++) if(ex::gate_depth(fake,m)!=3) std::exit(15);
#endif
    const bool bench=argc>1 && std::strcmp(argv[1],"bench")==0;
    cudaStream_t s;
    check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Weights p;
    int errors=0;
    for(int m:{1,2,3,4,5,6,7,8,9,16,32,112}) {
        errors+=!trial(s,p,m,false,h20,bench);
        if(m<=8) errors+=!trial(s,p,m,true,h20,bench);
    }
    check_cuda(cudaStreamDestroy(s));
    std::printf("20 exact cases, dispatch errors=%d\n",errors);
    return errors?9:0;
}
