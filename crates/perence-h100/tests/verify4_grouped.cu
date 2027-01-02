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
constexpr int m=4, k=2048, cols=512, ranks=8*m, experts=256;

struct Snapshot {
    std::vector<unsigned char> bytes;
    template<class T> void add(const T *p,int n) {
        auto start=reinterpret_cast<const unsigned char*>(p);
        bytes.insert(bytes.end(),start,start+sizeof(T)*n);
    }
};

// Packed router keys order signed BF16 logits first, then prefer the lower ID.
// Keep the existing warp selector as an independent reference for probabilities.
__global__ void check_rank(const float *keys,int *ids,float *scores) {
    int i=blockIdx.x,t=threadIdx.x;
    if(i%2) {
        float v=hopper::verify_top8(keys+(i/2)*256,ids+i*8,t);
        hopper::verify_scores(v,scores+i*8,t);
    } else best_eight<true>(keys+(i/2)*256,ids+i*8,scores+i*8,t,0);
}

static bool rank_cases() {
    constexpr int n=260;
    Buffer<float> keys(n*256),scores(n*16);
    Buffer<int> ids(n*16);
    for(int i=0;i<n;i++) for(int j=0;j<256;j++) {
        // Force all eight winners into a single lane, then exercise ties,
        // signed zeros and dense scores near the eighth place.
        float x=i<32 ? (j/4%32==i?1.f:-2.f)
               : i==32 ? (j%2?-0.f:0.f)
               : i==33 ? -float(255-j)
               : i<64 ? float((i*j)%7-6)
               : sample(i*256+j)*32.f;
        x=float(BF(x));
        unsigned bits;
        std::memcpy(&bits,&x,sizeof(bits));
        unsigned ordered=x==0?0x80000000u:(bits>>31?~bits:bits^0x80000000u);
        bits=(ordered&0xffff0000u)|(0xffffu-j);
        std::memcpy(keys.p+i*256+j,&bits,sizeof(bits));
    }
    check_rank<<<2*n,32>>>(keys.p,ids.p,scores.p);
    check_cuda(cudaDeviceSynchronize());
    for(int i=0;i<n;i++) {
        if(std::memcmp(ids.p+i*16,ids.p+i*16+8,8*sizeof(int)) ||
           std::memcmp(scores.p+i*16,scores.p+i*16+8,8*sizeof(float)))return false;
    }
    return true;
}

// Check the graph topology separately from numeric equivalence. The
// unlinked and general-purpose fallbacks must not use the four-row grids.
static bool verify_grid(cudaGraph_t graph,bool linked) {
    size_t count=0;
    check_cuda(cudaGraphGetNodes(graph,nullptr,&count));
    std::vector<cudaGraphNode_t> nodes(count);
    check_cuda(cudaGraphGetNodes(graph,nodes.data(),&count));
    int gate=0,mid=0,down=0;
    for(auto node:nodes) {
        cudaGraphNodeType type;
        check_cuda(cudaGraphNodeGetType(node,&type));
        if(type!=cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams p{};
        check_cuda(cudaGraphKernelNodeGetParams(node,&p));
        if(p.blockDim.x!=128 || p.blockDim.y!=1 || p.gridDim.z!=1) continue;
        if(p.gridDim.x==64 && p.gridDim.y==16 && p.sharedMemBytes==6*72*128) gate++;
        if(p.gridDim.x==256 && p.gridDim.y==4 && p.sharedMemBytes==2*64*128+4*8*128) down++;
        if(p.gridDim.x==32+256 && p.gridDim.y==1) mid++;
    }
    if(gate==int(linked) && mid==int(linked) && down==int(linked)) return true;
    std::fprintf(stderr,"verify graph linked=%d gate=%d quant+shared=%d down=%d\n",
                 int(linked),gate,mid,down);
    return false;
}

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
    if(!rank_cases()) return 15;
    Buffer<float> x(m*k),low(m*256),raw(m),scores(ranks),out(m*k),xs(m);
    Buffer<int8_t> dummy(m*k),gu(experts*2*cols*k),down(experts*k*cols);
    Buffer<float> gs(experts*128),ds(experts*64);
    Buffer<int> ids(ranks);
    Buffer<BF> packed(m*k),router(256*k),gate(k),a(2*cols*k),b(k*cols),scratch(m*10240+128);
    Buffer<unsigned char> temp(ex::bytes(m)+256);
    for(size_t j=0;j<gu.n/8;j++) gu[j]=e4(int(mix_bits(j+71)%31)-15);
    for(size_t j=0;j<down.n/8;j++) down[j]=e4(int(mix_bits(j+33)%31)-15);
    for(int i=1;i<8;i++) {
        check_cuda(cudaMemcpy(gu.p+gu.n/8*i,gu.p,gu.n/8,cudaMemcpyDefault));
        check_cuda(cudaMemcpy(down.p+down.n/8*i,down.p,down.n/8,cudaMemcpyDefault));
    }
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
        if(plan.verify4_grouped!=bool(mask)) std::exit(4);
        if(mask==2) {
            check_cuda(cudaMemsetAsync(&ws.tiles[0].x,0,sizeof(int),s));
            check_cuda(hopper::project_route_four(s,packed.p,router.p,a.p,low.p,scratch.p,
                                                  ws,x.p,gate.p,raw.p,scores.p));
            plan.extra={nullptr,nullptr,b.p,scratch.p};
            plan.prepared=true;
            plan.h20_verify4=true;
        } else {
            hopper::schedule_decode(sched,s,plan,x.p,router.p,a.p,b.p,low.p,scratch.p,
                ws.terms+ranks*k,m);
            plan.prepared=hopper::route_plan(s,low.p,scores.p,x.p,gate.p,raw.p,nullptr,xs.p,ws,true);
        }
        plan.bf16_shared=true;
        plan.block_input=x.p;
        check_cuda(ex::execute(s,dummy.p,xs.p,plan,scores.p,gu.p,gs.p,down.p,ds.p,
            out.p,m,temp.p,nullptr,nullptr,nullptr,nullptr,raw.p,nullptr));
    };
    cudaGraphExec_t executable[3];
    for(int mask=0;mask<3;mask++) {
        cudaGraph_t graph;
        check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        run(mask);
        check_cuda(cudaStreamEndCapture(s,&graph));
        if(!verify_grid(graph,mask==2)) return 17;
        check_cuda(cudaGraphInstantiate(&executable[mask],graph,0));
        check_cuda(cudaGraphDestroy(graph));
    }
    for(int kind=0;kind<34;kind++) {
        // One-hot row tags force 8, 17, 8 (tied) or 32 distinct experts.
        for(int j=0;j<m*k;j++)
            x[j]=j%k<m?float(j/k==j%k):sample(j+kind*1231);
        for(int j=0;j<m*k;j++)packed[j]=BF(x[j]);
        std::fill_n(router.p,router.n,BF(0.f));
        for(int r=0;r<m;r++) for(int i=0;i<8;i++) {
            int id=(kind==3?8:kind==1?3:0)*r+i;
            router[id*k+r]=BF(kind==2?1.f:1.f+i*.125f);
        }
        // Cover high IDs, negative scores, equal BF16 keys and dense router weights.
        if(kind==4) for(int j=0;j<256;j++) for(int r=0;r<m;r++)
            router[j*k+r]=BF(float(j-255)*.125f);
        if(kind>=5) for(size_t j=0;j<router.n;j++)router[j]=BF(sample(j+kind*1701)*.05f);
        if(kind>=9) {
            int count=kind-1;
            std::fill_n(router.p,router.n,BF(0.f));
            for(int j=0;j<ranks;j++)
                router[(255-j%count)*k+j/8]=BF(2.f-(j%8)*.125f);
        }
        Snapshot ref;
        for(int mask=0;mask<3;mask++) for(int replay=0;replay<3;replay++) {
            check_cuda(cudaMemsetAsync(temp.p,0xcd,temp.n,s));
            check_cuda(cudaMemsetAsync(out.p,0xff,out.n*sizeof(float),s));
            check_cuda(cudaMemsetAsync(scratch.p,0xcd,scratch.n*sizeof(BF),s));
            if(replay) check_cuda(cudaGraphLaunch(executable[mask],s));
            else run(mask);
            check_cuda(cudaStreamSynchronize(s));
            int groups=ws.tiles[0].x;
            if(kind<5 && groups!=(kind==3?32:kind==1?17:8)) return 5;
            if(groups<8 || groups>32) return 12;
            if(kind>=9 && groups!=kind-1) return 16;
            int by_rank[ranks];
            std::fill_n(by_rank,ranks,-1);
            bool seen[256]={};
            for(int j=1;j<=groups;j++) {
                int4 tile=ws.tiles[j];
                if(tile.x<0 || tile.x>=256 || seen[tile.x] || tile.z<1 || tile.z>m ||
                   tile.y<0 || tile.y>ranks-tile.z) return 13;
                seen[tile.x]=true;
                unsigned peers=0;
                for(int t=0;t<tile.z;t++) {
                    int rank=ws.sorted[tile.y+t];
                    if(rank<0 || rank>=ranks || by_rank[rank]!=-1) return 14;
                    by_rank[rank]=tile.x;
                    peers|=1u<<rank;
                }
                if(mask==2 && unsigned(tile.w)!=peers) return 17;
            }
            for(size_t i=ex::bytes(m);i<temp.n;i++) if(temp[i]!=0xcd) return 6;
            for(size_t i=m*10240;i<scratch.n;i++) {
                unsigned short v;
                std::memcpy(&v,&scratch[i],2);
                if(v!=0xcdcd) return 7;
            }
            Snapshot got;
            got.add(by_rank,ranks);
            for(int j=0;j<m*256;j++) {
                // The fused router encodes the tie-break index alongside the upper 16 bits.
                unsigned bits;
                std::memcpy(&bits,&low[j],4);
                if(mask!=2) {
                    unsigned key=low[j]==0?0x80000000u:(bits>>31?~bits:bits^0x80000000u);
                    bits=(key&0xffff0000u)|(0xffffu-j%256);
                }
                got.add(&bits,1);
            }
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
        std::printf("case=%d bitwise pass (%zu bytes, eager + two graph replays, 3 paths)\n",
                    kind,ref.bytes.size());
    }
    if(argc>1 && std::strcmp(argv[1],"bench")==0) {
        cudaEvent_t start,end;
        check_cuda(cudaEventCreate(&start));
        check_cuda(cudaEventCreate(&end));
        for(int round=0;round<8;round++) for(int j=0;j<3;j++) {
            int mask=(j+round)%3;
            for(int i=0;i<20;i++) check_cuda(cudaGraphLaunch(executable[mask],s));
            check_cuda(cudaEventRecord(start,s));
            for(int i=0;i<200;i++) check_cuda(cudaGraphLaunch(executable[mask],s));
            check_cuda(cudaEventRecord(end,s));
            check_cuda(cudaEventSynchronize(end));
            float ms;
            check_cuda(cudaEventElapsedTime(&ms,start,end));
            std::printf("dense router round=%d mask=%d us=%.3f\n",round,mask,ms*5.f);
        }
        check_cuda(cudaEventDestroy(start));
        check_cuda(cudaEventDestroy(end));
    }
    for(auto graph:executable) check_cuda(cudaGraphExecDestroy(graph));
    check_cuda(cudaStreamDestroy(s));
}
