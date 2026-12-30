// Build as CUDA for the numerical/graph checks. A C++17 host compiler can
// independently evaluate all planning assertions with -x c++ -fsyntax-only.
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#ifdef __CUDACC__
#include "check.cuh"
#include "../kernels/history.cuh"
#include "../../perence-a100/kernels/attention.cuh"
#endif
#include "../kernels/final_moe.cuh"
#include "../kernels/final_attention.cuh"
#include "../kernels/dense_prefix.cuh"

namespace edge {
constexpr int capacity=1<<20, largest=8192;

constexpr int stride(int end,int m) {
    if(m>=256 && end/4>8192) return ((end/4+4095)/4096)*4096;
    int value=512;
    while(value<end/4) value*=2;
    return value;
}

constexpr uint64_t graph_id(int batch,int len,int tail,int span,int mode,bool one) {
    return (((uint64_t(batch)*16384+len)*8192+tail)*524288+span)*256+mode*2+one;
}

constexpr bool planning(int lo,int hi) {
    for(int m=lo;m<=hi;m++) {
        int first=hopper::first_expert_row(39,1,m,0,1,23);
        int kept=hopper::final_queries(m,stride(capacity,m),first);
        if(first!=(m>8?m-1:0) || kept!=(m>240?1:m)) return false;
        if(hopper::first_expert_row(39,1,m,0,0,20)!=first) return false;
        if(hopper::first_expert_row(39,1,m,0,0,4)!=(m>8?m:0)) return false;
        if(hopper::first_expert_row(39,1,m,0,m,2)!=0) return false;
        if(hopper::first_expert_row(39,1,m,8,1,8)!=0) return false;
        int n=hopper::final_queries(m,512,first);
        if(n<1 || n>m || (m>1024 && (n>4 || (m-n)%4))) return false;
        if((m-kept)*4096+kept*4096!=m*4096 || (m-1)*512+511>=largest*512) return false;
        if(m>=2052) {
            int p=hopper::prefix_rows(m);
            if(p>2048 || p<1744 || p%16 || m<=p) return false;
            if(!hopper::dense_prefix(true,1,m,0,0,7,stride(m,m))) return false;
            if(hopper::dense_prefix(true,1,m,0,1,7,stride(m+1,m))) return false;
        }
    }
    return true;
}
// Conservative upper bound, even before imposing m<=8192 and mode restrictions.
static_assert(graph_id(128,8192,8192,262144,255,true)<(uint64_t(1)<<63));
constexpr auto id=graph_id(1,2304,0,1024,6,true);
static_assert(hopper::prefix_graph_key(id,false)!=hopper::prefix_graph_key(id,true));
static_assert(stride(32771,256)==8192 && stride(32772,256)==12288);
static_assert(stride(32772,241)==16384 && stride(capacity,8192)==262144);
static_assert(planning(1,2048));
static_assert(planning(2049,4096));
static_assert(planning(4097,6144));
static_assert(planning(6145,8192));

#ifdef __CUDACC__
constexpr int guard=64, physical_pages=64;

__global__ void init_data(float *qkv,float *query,int8_t *bytes,float *scales) {
    int step=blockDim.x*gridDim.x;
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    for(int j=tid;j<largest*9216;j+=step) qkv[j]=(int((j*19257u)>>24)-128)*0x1p-7f;
    for(int j=tid;j<largest*4096;j+=step) query[j]=(int((j*29147311u)>>24)-128)*0x1p-7f;
    for(int j=tid;j<physical_pages*256*1024;j+=step) bytes[j]=int8_t(((j*22695477u)>>24)&0xbf);
    for(int j=tid;j<physical_pages*256*4;j+=step) scales[j]=.5f+float((j*1627u)%127)*0x1p-9f;
}

// Only 64 physical pages are needed. Deliberate aliasing of read-only data
// exercises the final logical page without supplying a full 1M-token prompt.
__global__ void init_maps(Row *rows,int *pages,int *top,int m,int end,int pass) {
    int step=blockDim.x*gridDim.x;
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int slot=pass+1;
    for(int j=tid;j<4*4096;j+=step)
        pages[j]=(j*37+pass*11)%physical_pages;
    for(int j=tid;j<m;j+=step)
        rows[j]={slot,end-m+j,end-m+j,0,0,0,-1,0};
    for(int i=tid;i<m*512;i+=step) {
        int groups=(end-m+i/512+1)/4;
        int col=pass==1?511-i%512:i%512;
        // Poison entries in the range where group_start must ignore top.
        top[i]=groups<=512?capacity:col*(groups-1)/511;
    }
}

__global__ void verify(const float *actual,const float *reference,int m,int keep,int *bad) {
    const int size=m*4096;
    const int step=blockDim.x*gridDim.x;
    for(int i=int(blockIdx.x*blockDim.x+threadIdx.x)-guard;i<size+guard;i+=step) {
        unsigned want=0xa5a5a5a5u;
        if(i>=0 && i<size) {
            want=i<(m-keep)*4096?0u:__float_as_uint(reference[i]);
            if(!isfinite(reference[i])) atomicMin(bad,i+guard);
        }
        if(want!=__float_as_uint(actual[i])) atomicMin(bad,i+guard);
    }
}

struct Case {
    int rows,end;
    bool prefix;
};

int run() {
    Buffer<int> pages(4*4096),top(largest*512),bad(1);
    Buffer<Row> rows(largest);
    Buffer<float> qkv(largest*9216),query(largest*4096),scales(physical_pages*256*4);
    Buffer<int8_t> bytes(physical_pages*256*1024);
    Buffer<float> reference(largest*4096),dst(largest*4096+guard*2),scratch(4*1024*1024);
    hopper::History cache{bytes.p,scales.p};
    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    init_data<<<512,256,0,stream>>>(qkv.p,query.p,bytes.p,scales.p);
    check_cuda(cudaStreamSynchronize(stream));
    for(Case c:{
        Case{97,97,false},Case{1024,2051,false},Case{1025,2051,false},Case{2051,2051,false},
        Case{241,32771,false},Case{241,32772,false},Case{256,32772,false},
        Case{4097,65536,false},Case{8192,capacity-3,false},Case{8192,capacity,false},
        Case{2052,2052,true},Case{2344,2344,true},Case{2345,2345,true},
        Case{4097,4097,true},Case{8192,8192,true}
    }) {
        int m=c.rows,span=stride(c.end,m);
        int keep=c.prefix?m:hopper::final_queries(m,span,m-1);
        auto candidate=[&]{
            if(c.prefix)
                hopper::prefix_attention(stream,rows.p,pages.p,qkv.p,query.p,cache,
                                          top.p,dst.p+guard,m);
            else
                check_cuda(hopper::final_attention(stream,rows.p,pages.p,qkv.p,query.p,
                                                    cache,top.p,dst.p+guard,m,span,keep,scratch.p));
        };
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        for(int pass=0;pass<3;pass++) {
            if(pass==1) {
                check_cuda(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
                candidate();
                check_cuda(cudaStreamEndCapture(stream,&graph));
                check_cuda(cudaGraphInstantiate(&exec,graph,0));
            }
            init_maps<<<128,256,0,stream>>>(rows.p,pages.p,top.p,m,c.end,pass);
            check_cuda(cudaMemsetAsync(reference.p,0xff,m*4096*sizeof(float),stream));
            check_cuda(cudaMemsetAsync(dst.p,0xa5,(m*4096+2*guard)*sizeof(float),stream));
            check_cuda(cudaMemsetAsync(bad.p,0x7f,sizeof(int),stream));
            if(span<=512 && m<=1024)
                sparse80::short_attention(stream,rows.p,pages.p,qkv.p,query.p,cache,
                                           top.p,reference.p,m,scratch.p);
            else
                launch_attention(stream,rows.p,pages.p,qkv.p,query.p,cache,
                                 top.p,reference.p,m,m,span,scratch.p);
            if(!pass) candidate();
            else check_cuda(cudaGraphLaunch(exec,stream));
            verify<<<512,256,0,stream>>>(dst.p+guard,reference.p,m,keep,bad.p);
            check_cuda(cudaStreamSynchronize(stream));
            if(bad[0]!=0x7f7f7f7f) {
                std::fprintf(stderr,"m=%d end=%d pass=%d word=%d\n",m,c.end,pass,bad[0]-guard);
                return 1;
            }
        }
        check_cuda(cudaGraphExecDestroy(exec));
        check_cuda(cudaGraphDestroy(graph));
        std::printf("rows=%d end=%d stride=%d keep=%d graphs=2 guards=ok\n",m,c.end,span,keep);
    }
    check_cuda(cudaStreamDestroy(stream));
    std::puts("PASS 15 attention shapes, 30 graph replays, remapped slots and output guards");
    return 0;
}
#endif
}

#ifdef __CUDACC__
int main() {return edge::run();}
#endif
