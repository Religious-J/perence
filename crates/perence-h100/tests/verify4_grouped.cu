#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/routing.cuh"
#include "../../perence-a100/kernels/hyper.cuh"
inline void check(cudaError_t rc) { check_cuda(rc); }
#include "../kernels/shared_bf16.cuh"
#include <cstring>

namespace ex=hopper::experts;
constexpr int m=4, k=2048, cols=512, ranks=8*m, experts=32;

struct Snapshot {
    std::vector<unsigned char> bytes;
    template<class T> void add(const T *p,int n) {
        auto start=reinterpret_cast<const unsigned char*>(p);
        bytes.insert(bytes.end(),start,start+sizeof(T)*n);
    }
};

int main(int argc,char **argv) {
    hopper::SharedSchedule sched;
    unsetenv("PERENCE_MOE_VERIFY4_GROUPED");
    sched.configure("down");
    if(!sched.use_grouped(4,true,true)) return 12;
    for(int i=0;i<2;i++) {
        setenv("PERENCE_MOE_VERIFY4_GROUPED",i?"1":"0",1);
        for(auto mode:{"down","serial","cta"}) {
            sched.configure(mode);
            for(int rows=1;rows<=64;rows++) for(int flags=0;flags<4;flags++) {
                bool enabled=i && rows==4 && flags==3 && sched.mode==hopper::Schedule::Down;
                if(sched.use_grouped(rows,flags&1,flags&2)!=enabled) return 13;
            }
        }
    }
    if(argc>1 && std::strcmp(argv[1],"host")==0) return 0;
    Buffer<float> x(m*k),low(m*256),raw(m),scores(ranks),out(m*k),xs(m);
    Buffer<int8_t> dummy(m*k),gu(experts*2*cols*k),down(experts*k*cols);
    Buffer<float> gs(experts*128),ds(experts*64);
    Buffer<int> ids(ranks);
    Buffer<BF> router(256*k),gate(k),a(2*cols*k),b(k*cols),scratch(m*10240+128);
    Buffer<unsigned char> temp(ex::bytes(m)+256);
    for(size_t j=0;j<gu.n;j++) gu[j]=e4(int(mix_bits(j+71)%31)-15);
    for(size_t j=0;j<down.n;j++) down[j]=e4(int(mix_bits(j+33)%31)-15);
    for(size_t j=0;j<gs.n;j++) gs[j]=(1.25f+sample(j+431))*.002f;
    for(size_t j=0;j<ds.n;j++) ds[j]=(1.25f+sample(j+731))*.004f;
    for(size_t j=0;j<a.n;j++) a[j]=BF(sample(j+913)*.05f);
    for(size_t j=0;j<b.n;j++) b[j]=BF(sample(j+939)*.07f);
    for(size_t j=0;j<gate.n;j++) gate[j]=BF(sample(j+796)*.05f);
    sched.configure("down");
    cudaStream_t s;
    check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    auto ws=ex::layout(temp.p,m,true);
    auto run=[&](int mask) {
        setenv("PERENCE_MOE_VERIFY4_GROUPED",mask?"1":"0",1);
        sched.configure("down");
        ex::Routes plan{ids.p};
        plan.verify4_grouped=sched.use_grouped(m,true,true);
        hopper::schedule_decode(sched,s,plan,x.p,router.p,a.p,b.p,low.p,scratch.p,
            ws.terms+ranks*k,m);
        if(plan.verify4_grouped!=bool(mask)) std::exit(4);
        plan.prepared=hopper::route_plan(s,low.p,scores.p,x.p,gate.p,raw.p,nullptr,xs.p,ws,true);
        plan.bf16_shared=true;
        plan.block_input=x.p;
        check_cuda(ex::execute(s,dummy.p,xs.p,plan,scores.p,gu.p,gs.p,down.p,ds.p,
            out.p,m,temp.p,nullptr,nullptr,nullptr,nullptr,raw.p,nullptr));
    };
    cudaGraphExec_t executable[2];
    for(int mask=0;mask<2;mask++) {
        cudaGraph_t graph;
        check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        run(mask);
        check_cuda(cudaStreamEndCapture(s,&graph));
        check_cuda(cudaGraphInstantiate(&executable[mask],graph,0));
        check_cuda(cudaGraphDestroy(graph));
    }
    for(int kind=0;kind<4;kind++) {
        // One-hot row tags force 8, 17, 8 (tied) or 32 distinct experts.
        for(int j=0;j<m*k;j++)
            x[j]=j%k<m?float(j/k==j%k):sample(j+kind*1231);
        std::fill_n(router.p,router.n,BF(0.f));
        for(int r=0;r<m;r++) for(int i=0;i<8;i++) {
            int id=(kind==3?8:kind==1?3:0)*r+i;
            router[id*k+r]=BF(kind==2?1.f:1.f+i*.125f);
        }
        Snapshot ref;
        for(int mask=0;mask<2;mask++) for(int replay=0;replay<3;replay++) {
            check_cuda(cudaMemsetAsync(temp.p,0xcd,temp.n,s));
            check_cuda(cudaMemsetAsync(out.p,0xff,out.n*sizeof(float),s));
            check_cuda(cudaMemsetAsync(scratch.p,0xcd,scratch.n*sizeof(BF),s));
            if(replay) check_cuda(cudaGraphLaunch(executable[mask],s));
            else run(mask);
            check_cuda(cudaStreamSynchronize(s));
            if(ws.tiles[0].x!=(kind==3?32:kind==1?17:8)) return 5;
            for(size_t i=ex::bytes(m);i<temp.n;i++) if(temp[i]!=0xcd) return 6;
            for(size_t i=m*10240;i<scratch.n;i++) {
                unsigned short v;
                std::memcpy(&v,&scratch[i],2);
                if(v!=0xcdcd) return 7;
            }
            Snapshot got;
            got.add(low.p,m*256);
            got.add(scores.p,ranks);
            got.add(raw.p,m);
            got.add(scratch.p,m*cols);
            int inv[ranks];
            std::fill_n(inv,ranks,-1);
            for(int i=0;i<ranks;i++) {
                int j=ws.sorted[i];
                if(j<0 || j>=ranks || inv[j]>=0) return 9;
                inv[j]=i;
            }
            // Route planning uses atomic slot allocation within each expert.
            for(int i:inv) {
                got.add(ws.hq+i*cols,cols);
                got.add(ws.hs+i*4,4);
            }
            got.add(ws.terms,(ranks+m)*k);
            got.add(out.p,m*k);
            for(int j=0;j<m*k;j++) if(!std::isfinite(out[j])) return 10;
            if(!mask && !replay) ref=got;
            else if(got.bytes!=ref.bytes) {
                auto diff=std::mismatch(got.bytes.begin(),got.bytes.end(),ref.bytes.begin());
                std::fprintf(stderr,"case=%d mask=%d replay=%d byte=%td\n",kind,mask,replay,diff.first-got.bytes.begin());
                return 11;
            }
        }
        std::printf("case=%d bitwise pass (%zu bytes, eager + two graph replays, 2 paths)\n",
                    kind,ref.bytes.size());
    }
    if(argc>1 && std::strcmp(argv[1],"bench")==0) {
        cudaEvent_t start,end;
        check_cuda(cudaEventCreate(&start));
        check_cuda(cudaEventCreate(&end));
        for(int round=0;round<8;round++) for(int j=0;j<2;j++) {
            int mask=(j+round)%2;
            for(int i=0;i<20;i++) check_cuda(cudaGraphLaunch(executable[mask],s));
            check_cuda(cudaEventRecord(start,s));
            for(int i=0;i<200;i++) check_cuda(cudaGraphLaunch(executable[mask],s));
            check_cuda(cudaEventRecord(end,s));
            check_cuda(cudaEventSynchronize(end));
            float ms;
            check_cuda(cudaEventElapsedTime(&ms,start,end));
            std::printf("32 experts round=%d mask=%d us=%.3f\n",round,mask,ms*5.f);
        }
        check_cuda(cudaEventDestroy(start));
        check_cuda(cudaEventDestroy(end));
    }
    for(auto graph:executable) check_cuda(cudaGraphExecDestroy(graph));
    check_cuda(cudaStreamDestroy(s));
}
