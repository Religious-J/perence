#include "check.cuh"
#include "../../perence-a100/kernels/primitives.cuh"
#include <cstring>
inline void check(cudaError_t rc){check_cuda(rc);}
#include "../kernels/verify_exchange.cuh"

__global__ void echo_rows(const Row *rows,int *tokens) {
    int i=threadIdx.x;
    tokens[i]=rows[i].token;
}
static int run(cudaStream_t s,bool draft) {
    DecodeExchange x;
    if(x.use(1,0,1,1,1) || x.propose(1,3,false,false)) return 1;
    x.setup(s,draft);
    if(!x.mapped)return 2;
    for(int m=1;m<=8;m++)for(int batch=1;batch<=2;batch++)for(int mode=0;mode<256;mode++) {
        bool want=batch==1 && (draft ? (mode==9 && (m==3 || m==4)) : (m==1 && mode==1));
        if(x.use(m,0,m,mode,batch)!=want || x.use(m,1,m,mode,batch) || x.use(m,0,m+1,mode,batch))return 3;
        int device_tokens[8]{};
        int *selected=x.output(device_tokens,m,0,m,mode,batch);
        if(selected!=(want?x.mapped->tokens:device_tokens) ||
           x.output(device_tokens,m,1,m,mode,batch)!=device_tokens ||
           x.output(device_tokens,m,0,m+1,mode,batch)!=device_tokens)return 9;
        if(x.propose(batch,m,false,false)!=(draft && batch==1 && m<=3)
           || x.propose(batch,m,true,false) || x.propose(batch,m,false,true))return 4;
    }
    Buffer<Row> rows(5);
    Buffer<BF> weight(24*2048),features(5*2048);
    Buffer<float> vision(4*2048),state(5*8192);
    for(int i=0;i<24*2048;i++) weight[i]=BF(sample(i+757));
    for(int i=0;i<4*2048;i++)vision[i]=sample(i+7101);
    for(int n:{1,3,4}) {
        if(draft!=(n>1))continue;
        auto launch=[&] {
            decode_embeddings<<<dim3(9,n),256,0,s>>>(x.mapped,weight.p,vision.p,rows.p,features.p,state.p);
            echo_rows<<<1,n,0,s>>>(rows.p,x.output(nullptr,n,0,n,draft?9:1,1));
        };
        cudaGraph_t graph;cudaGraphExec_t executable;
        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));launch();
        check(cudaStreamEndCapture(s,&graph));check(cudaGraphInstantiate(&executable,graph,0));
        check(cudaGraphDestroy(graph));
        for(int seed=0;seed<7;seed++) {
            Row host[4]{};
            std::vector<BF> inputs(2048*n);
            for(int i=0;i<n;i++)host[i]={seed&1,1024+i,2048+i,3*seed+i,1,2,(seed+i)%3?-1:i,0};
            for(int i=0;i<2048*n;i++)inputs[i]=BF(sample(i+seed*31));
            std::fill_n(state.p,5*8192,-34.5f);
            std::fill_n(features.p,5*2048,BF(-34.5f));
            x.stage(host,inputs.data(),n);
            if(seed==0)launch();else check(cudaGraphLaunch(executable,s));
            check(cudaStreamSynchronize(s));
            int out[5]={-1,-1,-1,-1,-1};
            x.read(out,n);
            if(std::memcmp(rows.p,host,sizeof(Row)*n) || std::memcmp(inputs.data(),features.p,n*4096))return 5;
            for(int i=0;i<n;i++){
                if(out[i]!=host[i].token)return 6;
                for(int j=0;j<8192;j++) {
                    float want=host[i].vision<0?float(weight[host[i].token*2048+j%2048]):vision[i*2048+j%2048];
                    if(state[i*8192+j]!=want)return 7;
                }
            }
            if(out[n]!=-1 || state[n*8192]!=-34.5f || float(features[n*2048])!=-34.5f)return 8;
        }
        check(cudaGraphExecDestroy(executable));
    }
    return 0;
}
int main(){
    cudaStream_t s;check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    for(bool draft:{false,true}){
        int rc=run(s,draft);
        if(rc){std::fprintf(stderr,"FAIL draft=%d rc=%d\n",draft,rc);return rc;}
    }
    check(cudaStreamDestroy(s));
    std::puts("PASS exchange dispatch, text and vision rows, 1/3/4 rows, PLE, changed tokens and graph replays");
}
