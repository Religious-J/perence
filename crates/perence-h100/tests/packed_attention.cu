// Packed prefill must not borrow KV from a neighbouring sequence, even when
// its first live row starts in an earlier page or a different prefix.
#include "check.cuh"
#include "../../perence-a100/kernels/attention.cuh"
#include "../kernels/h20_verify.cuh"
#include <cstring>

namespace {
constexpr int Slots=6,Pages=8,Max=3072;
constexpr int Data=Slots*Pages*256*1024;
void policy() {
    hopper::H20Verify off{},h{true,true,false},row{false,false,true};
    for(auto model:{h,row}) {
        if(model.packed_attention(2048,2,1024)!=1024 ||
           model.packed_attention(1536,3,512)!=512 ||
           model.packed_attention(2047,2,1024)!=1 ||
           model.packed_attention(1024,2,512)!=1 ||
           model.packed_attention(1800,1,1800)!=1 ||
           model.packed_attention(2049,0,0)!=1 ||
           off.packed_attention(2048,2,1024)!=1)std::exit(3);
    }
}

template<class F>
float average(cudaStream_t stream,F run) {
    cudaEvent_t a,b;
    check_cuda(cudaEventCreate(&a));check_cuda(cudaEventCreate(&b));
    for(int i=0;i<5;i++)run();
    check_cuda(cudaEventRecord(a,stream));
    for(int i=0;i<40;i++)run();
    check_cuda(cudaEventRecord(b,stream));check_cuda(cudaEventSynchronize(b));
    float ms;
    check_cuda(cudaEventElapsedTime(&ms,a,b));
    check_cuda(cudaEventDestroy(a));check_cuda(cudaEventDestroy(b));
    return 1000.f*ms/40;
}
}
int main(int argc,char**) {
    policy();
    cudaStream_t stream;
    check_cuda(cudaStreamCreate(&stream));
    Buffer<Row> rows(Max);
    Buffer<int> pages(Slots*4096),top(Max*512);
    Buffer<BF> cache(Data);
    Buffer<float> raw(Max*9216),query(Max*4096),ref(Max*4096),out(Max*4096+64);
    for(int i=0;i<Slots;i++)for(int j=0;j<Pages;j++)
        pages[i*4096+j]=((i*Pages+j)*13+11)%(Slots*Pages);
    for(int i=0;i<Data;i++)cache[i]=BF(4.f*sample(i+731));
    for(int i=0;i<Max*9216;i++)raw[i]=sample(i+5);
    for(int i=0;i<Max*4096;i++)query[i]=sample(i+7);
    struct Case{int count,len,offset;};
    for(Case c: {Case{2,1024,0},Case{4,512,128},Case{3,359,15},Case{6,257,255},Case{2,1536,512}}){
        int m=c.count*c.len;
        for(int i=0;i<m;i++) {
            int slot=(i/c.len*5+2)%Slots;
            rows[i]={slot,i%c.len+c.offset*(i/c.len%2),0,0,0,0,-1,0};
        }
        std::fill_n(out.p,m*4096+64,91.f);
        auto run=[&](int len,float *dest){
            launch_attention(stream,rows.p,pages.p,raw.p,query.p,cache.p,top.p,dest,m,len,512,nullptr);
        };
        auto model=hopper::H20Verify::select(nullptr,78,true,130101);
        int len=model.packed_attention(m,c.count,c.len);
        if(len!=c.len)return 4;
        run(1,ref.p);run(len,out.p);
        check_cuda(cudaStreamSynchronize(stream));
        for(int i=0;i<m*4096;i++){
            if(!std::isfinite(ref[i]) || std::memcmp(&ref[i],&out[i],sizeof(float))) {
                std::fprintf(stderr,"FAIL %dx%d at %d, ref=%a out=%a\n",c.count,c.len,i,ref[i],out[i]);
                return 1;
            }
        }
        for(int i=0;i<64;i++)if(out[m*4096+i]!=91.f)return 5;
        std::printf("PASS packed QSA %dx%d start=%d",c.count,c.len,c.offset);
        if(argc>1){
            float a=average(stream,[&]{run(1,ref.p);});
            float b=average(stream,[&]{run(len,out.p);});
            std::printf(" scalar=%.1f dense=%.1f us",a,b);
        }
        std::puts("");
    }
    check_cuda(cudaStreamDestroy(stream));
}
