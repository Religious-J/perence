// Reuse the real draft test device and its parameter loader. Compare the
// entire vocabulary before checking selection, probabilities and token IDs.
#define main draft_base_test_driver
#include "draft.cu"
#undef main

__global__ void seed_matrix(BF *p,int n,unsigned seed,float scale) {
    for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256){
        unsigned x=(unsigned(i)+seed)*0x9e3779b9u;
        x=(x^(x>>13))*0x85ebca77u;
        p[i]=BF((int(x>>20)-2048)*scale);
    }
}
template<typename T>
static void snapshot(std::vector<unsigned char>&dst,const T *a,size_t n) {
    size_t start=dst.size();
    dst.resize(start+n*sizeof(T));
    check(cudaMemcpy(dst.data()+start,a,n*sizeof(T),cudaMemcpyDeviceToHost));
}
int main(int argc,char**) {
    TestDevice d;
    d.slots=2;d.chunk=64;
    auto s=d.stream;
    int serial=73;
    auto weights=[&](int n,float scale=0x1p-17f) {
        auto b=d.alloc<BF>(n);
        seed_matrix<<<1024,256,0,s>>>(b,n,++serial*913,scale);return b;
    };
    auto *head=weights(248320*2048),*embed=weights(248320*2048,0x1p-11f);
    auto *ring=weights(2*A100Draft::slot_values,0x1p-11f);
    A100Draft a{};
    a.init(d,embed,nullptr,nullptr,ring,nullptr,nullptr,0,head);
    for(auto &l:a.layers) {
        l.qkv=weights(2560*2048);l.out=weights(2048*2048);
        l.attn_conv=weights(4*2048,0x1p-12f);l.mlp_conv=weights(4*2048,0x1p-12f);
        l.attn_proj=weights(512*2048);l.mlp_proj=weights(512*2048);
        l.gate_up=weights(2*6144*2048);l.down=weights(2048*6144);
    }
    a.pred=weights(248320*256);a.succ=weights(248320*256);
    a.projection=weights(256*2048);
    auto *anchors=d.alloc<Row>(1);
    auto *temps=d.alloc<float>(1),*uniforms=d.alloc<float>(7);
    check(cudaStreamSynchronize(s));
    put(temps,std::vector<float>{.8f});
    put(uniforms,std::vector<float>{.13f,.87f,.5f,.27f,.11f,.8f,.02f});
    constexpr int modes=2;
    for(int batch:{1,2,64}) for(int steps=1;steps<=7;steps++) {
        REQUIRE(A100Draft::prefix_rows(false,batch,steps)==8);
        REQUIRE(A100Draft::prefix_rows(true,batch,steps)==(batch==1 && steps<=3?steps+1:8));
    }
    for(int steps:{3,1,2,4,5,6,7}) {
        cudaGraphExec_t exec[modes];
        auto run=[&](int mode,bool sample) {
            a.h20_compact=mode!=0;
            check(a.propose(d,anchors,1,steps,sample?temps:nullptr,sample?uniforms:nullptr));
        };
        for(int i=0;i<modes;i++){
            cudaGraph_t g;
            check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));run(i,true);
            check(cudaStreamEndCapture(s,&g));check(cudaGraphInstantiate(&exec[i],g,0));
            check(cudaGraphDestroy(g));
        }
        for(int pos:{0,1,13,31,32,63,64,127,128,1024,1092,2044,2047,2048,2051,8191}) {
            put(anchors,std::vector<Row>{{pos%2,pos,pos,pos+163,0,0,-1,0}});
            std::vector<unsigned char> ref;
            for(int i=0;i<modes;i++) {
                check(cudaMemsetAsync(a.block,0xaa+i,8*2560*sizeof(BF),s));
                check(cudaMemsetAsync(a.work,0x70+i,8*2048*sizeof(float),s));
                if(pos==1 || pos==1024)run(i,false);
                else check(cudaGraphLaunch(exec[i],s));
                check(cudaStreamSynchronize(s));
                auto logits=readback(a.logits,steps*248320);
                for(float v:logits)REQUIRE(std::isfinite(v));
                std::vector<unsigned char> got;
                snapshot(got,a.norm,steps*2048);
                snapshot(got,a.coeff,steps*256);
                snapshot(got,a.logits,steps*248320);
                snapshot(got,a.values,steps*16);
                snapshot(got,a.ids,steps*16);
                snapshot(got,a.probs,steps*16);
                snapshot(got,a.tokens,steps);
                if(!i)ref=got;
                else if(got!=ref){
                    auto diff=std::mismatch(ref.begin(),ref.end(),got.begin()).first-ref.begin();
                    std::fprintf(stderr,"FAIL steps=%d pos=%d mode=%d byte=%td\n",steps,pos,i,diff);return 1;
                }
            }
        }
        std::printf("PASS draft steps=%d full logits, selection, candidate IDs, probabilities, tokens, 16 contexts\n",steps);
        if(argc>1 && steps==3) {
            put(anchors,std::vector<Row>{{0,1092,1092,259,0,0,-1,0}});
            cudaEvent_t first,last;
            check(cudaEventCreate(&first));check(cudaEventCreate(&last));
            for(int n=0;n<11;n++)for(int j=0;j<modes;j++) {
                int mode=(n*3+j)%modes;
                for(int i=0;i<8;i++)check(cudaGraphLaunch(exec[mode],s));
                check(cudaEventRecord(first,s));
                for(int i=0;i<65;i++)check(cudaGraphLaunch(exec[mode],s));
                check(cudaEventRecord(last,s));check(cudaEventSynchronize(last));
                float ms;check(cudaEventElapsedTime(&ms,first,last));
                std::printf("draft,%d,%d,%d,%.4f\n",steps,n,mode,ms/.065f);
            }
            check(cudaEventDestroy(first));check(cudaEventDestroy(last));
        }
        for(auto e:exec) check(cudaGraphExecDestroy(e));
    }
    return 0;
}
