// Build independently from the repo root. No weight files needed.
#include "../kernels/engine.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstring>

namespace {
constexpr int K=2048, R=4, N=vocab;
template<class T> T *storage(size_t count) {
    T *p;
    check(cudaMalloc(&p,count*sizeof(T)));
    return p;
}
template<class T> std::vector<T> copy_from(T *p,size_t count) {
    std::vector<T> v(count);
    check(cudaMemcpy(v.data(),p,sizeof(T)*count,cudaMemcpyDeviceToHost));
    return v;
}
template<class T> void require_same(const char *what,const std::vector<T> &expected,T *actual) {
    auto v=copy_from(actual,expected.size());
    for(size_t i=0;i<v.size();i++) if(std::memcmp(&v[i],&expected[i],sizeof(T))) {
        std::fprintf(stderr,"%s mismatch at %zu\n",what,i);
        std::exit(1);
    }
}

__global__ void init_head(BF *w,float *x) {
    int i=blockIdx.x*256+threadIdx.x;
    unsigned bits=(i^0xcafe4321u)*0x9e3779b1u;
    bits=(bits^(bits>>16))*0x85ebca6bu;
    w[i]=BF((int(bits>>16)-32768)*0x1p-20f);
    if(i<R*K) x[i]=(int(bits&65535u)-32768)*0x1p-15f;
}

__global__ void edge_scores(float *scores) {
    int i=blockIdx.x*256+threadIdx.x;
    int row=i/N,col=i%N;
    // Equal values across tile boundaries and exact +0/-0 ties. The final
    // row exercises non-finite propagation for greedy and NaN masking in draft.
    float x=row%4==0 ? 1.f+float(col%97)*0x1p-16f :
            row%4==1 ? (col&1 ? 0.f : -0.f) :
            row%4==2 ? (col==N-1 ? -1.f : -1.125f) :
                     (col==N-1 ? CUDART_NAN_F : col==4096 ? CUDART_INF_F : -2.f);
    scores[i]=x;
}

struct Buffers {
    BF *w=storage<BF>(size_t(N)*K), *packed=storage<BF>(R*K);
    static constexpr int Max=256;
    float *x=storage<float>(R*K), *scores=storage<float>(Max*N);
    draft80::Key *order=storage<draft80::Key>(Max*32*draft80::partitions);
    float *values=storage<float>(Max*16), *partial=storage<float>(Max*128);
    int *ids=storage<int>(Max*16), *choice=storage<int>(Max*128), *tokens=storage<int>(Max);
    cudaStream_t s;

    void project(bool draft,int rows,int mode) {
        if(!mode || draft) to_bf16<<<rows*2,256,0,s>>>(x,packed,rows*K);
        if(mode && !draft && rows==4)
            hopper::verify_head4<<<N/8,128,0,s>>>(packed,w,scores,N);
        else if(mode && !draft) check(hopper::project_short_head(s,packed,w,scores,rows,N));
        else hc80::run<K,8>(s,packed,w,scores,rows,N);
    }
    void select(bool draft,int rows,int mode) {
        if(mode) {
            if(draft) draft80::select_bf16(s,scores,order,values,ids,rows);
            else greedy_bf16_rows(s,scores,partial,choice,tokens,rows);
        } else if(draft) {
            draft80::round_head<<<rows*N/256,256,0,s>>>(scores);
            draft80::select(s,scores,nullptr,order,values,ids,rows,N,N);
        } else {
            round_bf16<<<rows*N/256,256,0,s>>>(scores,rows*N);
            max_word<<<dim3(128,rows),256,0,s>>>(scores,nullptr,N,partial,choice);
            max_word<<<dim3(1,rows),256,0,s>>>(partial,choice,128,nullptr,tokens);
        }
    }
    void verify(bool draft,int rows,bool edges) {
        auto prepare=[&](int mode) {
            if(edges) edge_scores<<<rows*N/256,256,0,s>>>(scores);
            else project(draft,rows,mode);
            check(cudaStreamSynchronize(s));
        };
        prepare(0);
        auto raw=copy_from(scores,rows*N);
        select(draft,rows,0);
        check(cudaStreamSynchronize(s));
        auto expected_ids=copy_from(draft?ids:tokens,rows*(draft?16:1));
        auto expected_values=draft?copy_from(values,rows*16):std::vector<float>{};
        {
            constexpr int mode=1;
            check(cudaMemsetAsync(scores,0x55,rows*N*sizeof(float),s));
            check(cudaMemsetAsync(draft?ids:tokens,0x55,expected_ids.size()*sizeof(int),s));
            if(draft) check(cudaMemsetAsync(values,0x55,expected_values.size()*sizeof(float),s));
            prepare(mode);
            require_same("FP32 before rounding",raw,scores);
            select(draft,rows,mode);
            check(cudaStreamSynchronize(s));
            require_same("ids",expected_ids,draft?ids:tokens);
            if(draft) require_same("scores",expected_values,values);
        }
    }
    // Reuse the same graph with different packed rows. Check the whole
    // vocabulary before the first BF16 conversion or argmax tie break.
    void replay_head() {
        cudaGraph_t g;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        project(false,4,1);
        check(cudaStreamEndCapture(s,&g));
        check(cudaGraphInstantiate(&exec,g,0));
        check(cudaGraphDestroy(g));
        for(int i=0;i<4;i++) {
            to_bf16<<<8,256,0,s>>>(x,packed,4*K);
            check(cudaMemsetAsync(packed+i*K,0,K*sizeof(BF),s));
            hc80::run<K,8>(s,packed,w,scores,4,N);
            check(cudaStreamSynchronize(s));
            auto expected=copy_from(scores,4*N);
            check(cudaMemsetAsync(scores,0x55,4*N*sizeof(float),s));
            check(cudaGraphLaunch(exec,s));
            check(cudaStreamSynchronize(s));
            require_same("replayed full-vocabulary FP32 scores",expected,scores);
        }
        check(cudaGraphExecDestroy(exec));
    }
    void bench(bool draft,int rows) {
        constexpr int reps=40, n=9;
        cudaGraphExec_t exec[2];
        for(int mode=0;mode<2;mode++) {
            cudaGraph_t g;
            check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            project(draft,rows,mode);
            select(draft,rows,mode);
            check(cudaStreamEndCapture(s,&g));
            check(cudaGraphInstantiate(&exec[mode],g,nullptr,nullptr,0));
            check(cudaGraphDestroy(g));
            for(int j=0;j<10;j++) check(cudaGraphLaunch(exec[mode],s));
        }
        cudaEvent_t start,end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        float samples[2][n];
        for(int i=0;i<n;i++) for(int j=0;j<2;j++) {
            int mode=(j+i)%2;
            check(cudaEventRecord(start,s));
            for(int k=0;k<reps;k++) check(cudaGraphLaunch(exec[mode],s));
            check(cudaEventRecord(end,s));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms,start,end));
            samples[mode][i]=ms*1000.f/reps;
        }
        for(int mode=0;mode<2;mode++) {
            std::sort(samples[mode],samples[mode]+n);
            std::printf("%s m=%d mode=%d median_us=%.3f min_us=%.3f max_us=%.3f\n",
                draft?"draft":"greedy",rows,mode,samples[mode][n/2],samples[mode][0],samples[mode][n-1]);
            check(cudaGraphExecDestroy(exec[mode]));
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
    }
};
}

int main() {
    cudaFuncAttributes head{};
    check(cudaFuncGetAttributes(&head,hopper::verify_head4));
    int blocks=0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,hopper::verify_head4,128,0));
    std::printf("verify_head4 registers=%d local=%zu blocks/SM=%d\n",
                head.numRegs,head.localSizeBytes,blocks);
    if(head.localSizeBytes || (head.binaryVersion==90 && blocks<12)) return 11;
    Buffers b;
    check(cudaStreamCreateWithFlags(&b.s,cudaStreamNonBlocking));
    init_head<<<N*K/256,256,0,b.s>>>(b.w,b.x);
    for(int rows: {1,3,4}) for(bool draft:{false,true}) for(bool edges:{false,true})
        if(!draft || rows!=1) b.verify(draft,rows,edges);
    std::puts("PASS m1/m3/m4: FP32 projection bits, draft ids+scores, greedy ids, BF16 ties and invalids");
    for(int rows:{33,48,64,96,128,192,Buffers::Max}) {
        if(!hopper::H20Verify::wide_rows(rows))return 12;
        for(bool draft:{false,true})b.verify(draft,rows,true);
    }
    std::puts("PASS wide target and draft selection with rounded ties, signed zeros and non-finite scores");
    b.replay_head();
    b.bench(true,3);
    for(int rows:{1,3,4}) b.bench(false,rows);
    check(cudaStreamDestroy(b.s));
}
