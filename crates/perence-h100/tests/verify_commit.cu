// A single request always commits a contiguous prefix. Replay each
// (verify length, accepted count) graph after changing the request slot.
#include "check.cuh"
#include "../../perence-a100/kernels/verify.cuh"
#include <cstring>
inline void check(cudaError_t rc) {check_cuda(rc);}
#include "../../perence-a100/kernels/graphs.cuh"
#include "../kernels/h20_verify.cuh"

template<class T> bool same(T *a,T *b,int count) {
    return !std::memcmp(a,b,count*sizeof(T));
}
int main() {
    constexpr int layers=30,slots=2;
    Buffer<float> trace(layers*4*8192),lex(4*8192);
    Buffer<float> a(slots*layers*conv_words),b(a.n),c(slots*ple_words),d(c.n);
    Buffer<BF> taps(4*10240),packed(taps.n);
    Buffer<int> take(1),map(4);
    Buffer<Row> rows(4),compacted(4);
    for(int i=0;i<4;i++) map[i]=i;
    for(size_t i=0;i<a.n;i++) a[i]=b[i]=sample(i+261);
    for(size_t i=0;i<c.n;i++) c[i]=d[i]=sample(i+176);
    for(size_t i=0;i<trace.n;i++)trace[i]=sample(i+199);
    for(size_t i=0;i<lex.n;i++)lex[i]=sample(i+289);
    for(size_t i=0;i<taps.n;i++)taps[i]=BF(sample(i+1289));
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Graphs<9> cache;
    for(int rep=0;rep<4;rep++)for(int len=2;len<=4;len++)for(int count=1;count<=len;count++) {
        for(int i=0;i<len;i++)rows[i]={rep%2,13+rep*8+i,0,1,i,i,-1,0};
        take[0]=count;
        trace[0]=sample(18+rep);
        lex[0]=sample(321+rep);
        commit_history<<<dim3(32,layers+1),256,0,s>>>(rows.p,take.p,len,slots,len,a.p,c.p,trace.p,lex.p);
        compact_taps<<<dim3(5,count),256,0,s>>>(rows.p,map.p,taps.p,compacted.p,packed.p);
        cache.run(s,hopper::commit_key(len,count),[&]{
            commit_history<<<dim3(32,layers+1),256,0,s>>>(rows.p,nullptr,len,slots,len,b.p,d.p,trace.p,lex.p,count);
        });
        check(cudaStreamSynchronize(s));
        if(!same(a.p,b.p,a.n) || !same(c.p,d.p,c.n) || !same(rows.p,compacted.p,count)
           || !same(taps.p,packed.p,count*10240)) {
            std::fprintf(stderr,"FAIL len=%d count=%d rep=%d\n",len,count,rep);
            return 1;
        }
    }
    if(cache.replays!=27) return 2;
    check(cudaStreamDestroy(s));
    std::puts("PASS all 9 prefix shapes, 27 graph replays, 2 slots, convolution, PLE and taps");
}
