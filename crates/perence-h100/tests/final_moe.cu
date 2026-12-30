#include "../kernels/engine.cu"
#include <cmath>
#include <cstdio>
#include <cstring>

// Initialize on device to avoid unified-memory migrations in timing.
template<class T>
__global__ void init_final_moe(T *p, int count, unsigned seed, float bias, float scale) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x) {
        unsigned u=unsigned(i)+seed;
        u=(u^(u>>16))*0x7feb352du;
        u=(u^(u>>15))*0x846ca68bu;
        u^=u>>16;
        if constexpr(std::is_same_v<T,int8_t>) p[i]=static_cast<int8_t>(u&0xbf);
        else p[i]=T(bias+scale*float(int(u&0xffff)-32768)*0x1p-15f);
    }
}

template<class T>
T *data_for_moe(Engine &e,int n,unsigned seed,float bias=0,float scale=1) {
    auto p=e.alloc<T>(n);
    init_final_moe<<<512,256,0,e.stream>>>(p,n,seed,bias,scale);
    check(cudaGetLastError());
    return p;
}

static Matrix expert_matrix(Engine &e,int n,int k,unsigned seed) {
    return {data_for_moe<int8_t>(e,n*k,seed),data_for_moe<float>(e,n,seed+1,.04f,.02f),n,k};
}

int main() {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    constexpr int maximum=8192,hidden=2048;
    auto owner=std::make_unique<Engine>();
    Engine &e=*owner;
    e.init_math();
    Layer l{};
    l.router=data_for_moe<BF>(e,256*hidden,3,0,.03f);
    l.shared=data_for_moe<BF>(e,hidden,5,0,.03f);
    l.gu=expert_matrix(e,256*1024,hidden,7);
    l.down=expert_matrix(e,256*hidden,512,9);
    l.shared_gu=expert_matrix(e,1024,hidden,11);
    l.shared_down=expert_matrix(e,hidden,512,13);
    e.x=data_for_moe<float>(e,maximum*hidden,15);
    e.bf_input=e.alloc<BF>(maximum*(hidden+256));
    e.workspace=e.alloc<unsigned char>(hopper::experts::bytes(maximum));
    e.ids=e.alloc<int>(maximum*8);
    e.routing=e.alloc<float>(maximum*8);
    e.low=e.alloc<float>(maximum*256);
    e.ab=e.alloc<float>(maximum);
    e.xq=e.alloc<int8_t>(maximum*hidden);
    e.xs=e.alloc<float>(maximum);
    e.y=e.alloc<float>(maximum*hidden);
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for(int m:{9,16,32,33,63,64,112,113,128,192,193,257,512,991,992,1024,1025,1535,1536,2048,2359,7679,7680,8192}) {
        int first=hopper::first_expert_row(39,1,m,0,1,5);
        if(first!=m-1) return 1;
        to_bf16<<<m*2,256,0,e.stream>>>(e.x,e.bf_input+256*m,m*hidden);
        auto *last=e.y+first*hidden;
        float want[hidden],actual[hidden],guard[hidden];
        e.moe(l,m,nullptr);
        check(cudaMemcpyAsync(want,last,sizeof(want),cudaMemcpyDeviceToHost,e.stream));
        check(cudaMemsetAsync(last-hidden,0xff,2*sizeof(want),e.stream));
        e.moe(l,m,nullptr,first);
        check(cudaMemcpyAsync(actual,last,sizeof(actual),cudaMemcpyDeviceToHost,e.stream));
        check(cudaMemcpyAsync(guard,last-hidden,sizeof(guard),cudaMemcpyDeviceToHost,e.stream));
        check(cudaStreamSynchronize(e.stream));
        for(int i=0;i<hidden;i++) {
            if(!std::isnan(guard[i]) || !std::isfinite(want[i]) ||
               std::memcmp(&want[i],&actual[i],sizeof(float))!=0) {
                std::fprintf(stderr,"Mismatch m=%d col=%d ref=%.9g candidate=%.9g guard=%.9g\n",
                             m,i,want[i],actual[i],guard[i]);
                return 2;
            }
        }
        auto measure=[&](int start) {
            constexpr int repeats=10;
            check(cudaEventRecord(a,e.stream));
            for(int j=0;j<repeats;j++) e.moe(l,m,nullptr,start);
            check(cudaEventRecord(b,e.stream));
            check(cudaEventSynchronize(b));
            float ms=0;
            check(cudaEventElapsedTime(&ms,a,b));
            return 1000.f*ms/repeats;
        };
        float full=measure(0),tail=measure(first);
        std::printf("final_moe rows=%d changed=0 full_us=%.3f last_us=%.3f saved_us=%.3f\n",
                    m,full,tail,full-tail);
    }
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    std::puts("PASS full versus last expert output at 24 shapes");
}
