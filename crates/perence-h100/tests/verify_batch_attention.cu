// Validate mixed positions and per-sequence compressor boundaries when
// decoding multiple independent sequences. Add an argument for graph timings.
#include "check.cuh"
#include "../../perence-a100/kernels/attention.cuh"
#include "../kernels/short_verify.cuh"
#include "../kernels/history.cuh"
#include <cstring>

namespace {
constexpr int Max=96,Slots=64,Pages=9,Tokens=Slots*Pages*256;
constexpr int Pad=256;

template<class T> __global__ void populate(T *cells,float *scale) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned x=unsigned(i)*1664525u+1013904223u;
    if constexpr(std::is_same_v<T,int8_t>) {
        // Both 0x7f and 0xff encode NaN in E4M3.
        cells[i]=static_cast<int8_t>((x&128)|(x%127));
    }
    else cells[i]=BF((int(x>>16)-32768)/16384.f);
    if(i<Tokens*4) scale[i]=.0001f*(3+x%67);
}

template<bool Bytes>
void compare(cudaStream_t s,bool timings) {
    using Cell=std::conditional_t<Bytes,int8_t,BF>;
    Buffer<Row> rows(Max);
    Buffer<int> pages(Slots*4096),top(Max*512);
    Buffer<Cell> cells(Tokens*1024);
    Buffer<float> scale(Tokens*4),qkv(Max*9216),ix(Max*128),q(Max*4096);
    Buffer<BF> qn(256),kn(256),ikn(128),raw(Tokens*raw_width),raw2(Tokens*raw_width);
    Buffer<BF> keys(Tokens*32),keys2(Tokens*32);
    Buffer<float> ref(Max*4096+Pad),got(Max*4096+Pad),a(Max*65536+Pad),b(Max*65536+Pad);
    for(int i=0;i<Slots;i++)for(int j=0;j<Pages;j++)
        pages[4096*i+j]=i*Pages+(j*7+4*i)%Pages;
    for(int i=0;i<256;i++){qn[i]=BF(sample(i+5));kn[i]=BF(sample(i+7));}
    for(int i=0;i<128;i++)ikn[i]=BF(sample(i+103));
    for(size_t i=0;i<qkv.n;i++) qkv[i]=sample(i+211)*2.f;
    for(size_t i=0;i<ix.n;i++) ix[i]=sample(i+921);
    std::fill_n(top.p,top.n,0);
    for(auto *v:{&raw,&raw2,&keys,&keys2})std::fill_n(v->p,v->n,BF(0));
    populate<<<cells.n/256,256,0,s>>>(cells.p,scale.p);
    check_cuda(cudaStreamSynchronize(s));
    auto cache=[&] {
        if constexpr(Bytes)return hopper::History{cells.p,scale.p};
        else return cells.p;
    }();
    cudaEvent_t begin,end;
    check_cuda(cudaEventCreate(&begin));check_cuda(cudaEventCreate(&end));
    for(int len:{1,2,3,4}) for(int batch:{2,4,8,16,24,32,48,64}) {
        int m=batch*len;
        if(m>Max)continue;
        cudaGraphExec_t graph[2];
        for(int v=0;v<2;++v) {
            cudaGraph_t g;
            check_cuda(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            if(!v) {
                save_heads<<<dim3(19,m),128,0,s>>>(rows.p,pages.p,qkv.p,qn.p,kn.p,q.p,cache,
                                                     ix.p,ikn.p,raw.p,keys.p,len);
                sparse80::split_grouped(s,rows.p,pages.p,qkv.p,q.p,cache,top.p,ref.p,m,a.p,4);
            } else check_cuda(sparse80::project_short(s,rows.p,pages.p,qkv.p,qn.p,kn.p,q.p,cache,
                         ix.p,ikn.p,raw2.p,keys2.p,got.p,m,b.p,len));
            check_cuda(cudaStreamEndCapture(s,&g));
            check_cuda(cudaGraphInstantiate(&graph[v],g,0));
            check_cuda(cudaGraphDestroy(g));
        }
        for(int context:{0,256,2051,1088}) {
            for(int i=0;i<m;i++) {
                int slot=i/len,n=context?context:131+((slot*409+1)%1917);
                // Deliberately vary offsets so a 4-token block may straddle
                // the beginning of one slot even if its neighbor is complete.
                int pos=n-len+i%len-(context==256?slot%7:0);
                rows[i]={slot,pos,pos+slot,0,0,0,-1,12345};
            }
            for(auto *v:{&ref,&got})std::fill_n(v->p,m*4096+Pad,-37.f);
            std::fill_n(b.p+m*65536,Pad,-43.f);
            for(auto g:graph)check_cuda(cudaGraphLaunch(g,s));
            check_cuda(cudaStreamSynchronize(s));
            if(std::memcmp(ref.p,got.p,(m*4096+Pad)*sizeof(float)) ||
               std::memcmp(a.p,b.p,m*16*4*258*sizeof(float)) ||
               std::memcmp(raw.p,raw2.p,raw.n*sizeof(BF)) ||
               std::memcmp(keys.p,keys2.p,keys.n*sizeof(BF))) {
                std::fprintf(stderr,"attention mismatch kv=%zu batch=%d len=%d context=%d\n",
                             sizeof(Cell),batch,len,context);
                std::exit(3);
            }
            for(int j=0;j<Pad;j++)if(b[m*65536+j]!=-43.f)std::exit(4);
            for(int j=0;j<4096*m;j++)if(!std::isfinite(got[j])) {
                std::fprintf(stderr,"non-finite kv=%zu m=%d n=%d at %d\n",sizeof(Cell),m,context,j);
                std::exit(5);
            }
            if(timings && (len==1 || len==4) && context) {
                float times[2][7];
                for(int i=-1;i<7;i++)for(int j=0;j<2;j++) {
                    int id=(i+j+1)%2;
                    check_cuda(cudaEventRecord(begin,s));
                    for(int k=0;k<16;k++)check_cuda(cudaGraphLaunch(graph[id],s));
                    check_cuda(cudaEventRecord(end,s));check_cuda(cudaEventSynchronize(end));
                    if(i>=0) check_cuda(cudaEventElapsedTime(&times[id][i],begin,end));
                }
                for(auto &t:times)std::sort(t,t+7);
                std::printf("kv=%zu batch=%d len=%d m=%d n=%d old=%.2f us new=%.2f us\n",
                             sizeof(Cell),batch,len,m,context,times[0][3]*62.5,times[1][3]*62.5);
            }
        }
        for(auto g:graph) check_cuda(cudaGraphExecDestroy(g));
    }
    check_cuda(cudaEventDestroy(begin));check_cuda(cudaEventDestroy(end));
    std::printf("PASS batched projection, FP32 states, output, KV index, partial and full tiles KV=%zu\n",sizeof(Cell));
}
}

int main(int argc,char**) {
    for(int batch:{1,2,4,8,16,17,32,64})for(int len:{1,2,3,4,5})for(int tail:{0,1})
        for(int lo:{1,49,128,129,512,1024})for(int hi:{129,511,512,1024,2051,2052}) {
            if(lo>hi)continue;
            bool expect=batch>=2 && len<=4 && batch*len<=16 && !tail && lo>128 && hi<=2051
                        && (batch*len<=8 || hi>=512);
            if(sparse80::batch_window(batch,len,tail,lo,hi)!=expect)return 6;
        }
    cudaStream_t s;check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    compare<false>(s,argc>1);
    compare<true>(s,argc>1);
    check_cuda(cudaStreamDestroy(s));
}
