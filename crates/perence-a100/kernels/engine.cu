#include "machine.cuh"
#include "graphs.cuh"
#include "pages.cuh"
#include "routing.cuh"
#include "verify.cuh"
#include "vision.cuh"
#include "sampling.cuh"
#include "delta.cuh"
#ifdef PERENCE_HOPPER
#include "../../perence-h100/kernels/shared_bf16.cuh"
#include "../../perence-h100/kernels/h20_shared_batch.cuh"
#include "../../perence-h100/kernels/bf_decode.cuh"
#include "../../perence-h100/kernels/verify_out.cuh"
#include "../../perence-h100/kernels/short_verify.cuh"
#include "../../perence-h100/kernels/h20_verify.cuh"
#include "../../perence-h100/kernels/batch_projection.cuh"
#include "../../perence-h100/kernels/h20_prompt_gemm.cuh"
#include "../../perence-h100/kernels/packed_prefill.cuh"
#endif

constexpr int vocab=248320;
#ifdef PERENCE_HOPPER
// Each contiguous tile reserves 16 bits for a descending score and 16
// for the local tie break. Invalid scores dominate and propagate -1.
template<int Chunks=1>
__global__ void max_word_bf16(const float4 *logits,float *values,int *ids) {
    int t=threadIdx.x,base=blockIdx.x*256*Chunks;
    unsigned key=0;
    #pragma unroll
    for(int pass=0;pass<Chunks;pass++) {
        int i=base+pass*256+t;
        if(i>=vocab/4) break;
        float4 v=logits[blockIdx.y*(vocab/4)+i];
        float row[]={v.x,v.y,v.z,v.w};
        #pragma unroll
        for(int j=0;j<4;j++) {
            float score=float(BF(row[j]));
            int local=(i-base)*4+j;
            unsigned k=isfinite(score)?bf16_key(score,local):0xffffffffu;
            key=max(key,k);
        }
    }
    __shared__ unsigned best[8];
    key=__reduce_max_sync(0xffffffff,key);
    if(t%32==0) best[t/32]=key;
    __syncthreads();
    if(t<32) {
        key=__reduce_max_sync(0xffffffff,t<8?best[t]:0u);
        if(!t) {
            int at=blockIdx.y*gridDim.x+blockIdx.x;
            values[at]=key==0xffffffffu?CUDART_INF_F:bf16_score(key);
            ids[at]=key==0xffffffffu?-1:base*4+(0xffff-int(key&0xffff));
        }
    }
}
#endif

__global__ void max_word(const float *scores,const int *ids,int n,float *values,int *tokens) {
    int t=threadIdx.x,b=blockIdx.y;
    float m=-CUDART_INF_F;
    int id=vocab;
    for(int i=t+256*blockIdx.x;i<n;i+=256*gridDim.x) {
        float x=scores[b*n+i];
        int j=ids?ids[b*n+i]:i;
        if(!isfinite(x)) {x=CUDART_INF_F;j=-1;}
        if(x>m || (x==m && j<id)) {m=x; id=j;}
    }
    winner(m,id);
    __shared__ float partial[8];
    __shared__ int index[8];
    if(t%32==0) {partial[t/32]=m; index[t/32]=id;}
    __syncthreads();
    if(t<32) {
        m=t<8?partial[t]:-CUDART_INF_F;
        id=t<8?index[t]:vocab;
        winner(m,id);
        if(t==0) {
            if(values) values[b*gridDim.x+blockIdx.x]=m;
            tokens[b*gridDim.x+blockIdx.x]=id;
        }
    }
}

#ifdef PERENCE_HOPPER
inline void greedy_bf16_rows(cudaStream_t s,float *logits,float *partial,int *choice,int *tokens,int rows) {
    constexpr int tiles=(vocab+2047)/2048;
    static_assert(tiles<=128);
    max_word_bf16<2><<<dim3(tiles,rows),256,0,s>>>(reinterpret_cast<float4*>(logits),partial,choice);
    max_word<<<dim3(1,rows),256,0,s>>>(partial,choice,tiles,nullptr,tokens);
}
#endif

__global__ void state_copy(float *states,float *conv,float *ple,int src,int dst,int slots) {
    int i=(blockIdx.x*256+threadIdx.x)*4,layer=blockIdx.y;
    float *p;
    int width;
    if(i<state_words) {p=states+layer*state_words; width=30*state_words;}
    else if(i<state_words+conv_words) {p=conv+size_t(layer)*slots*conv_words; width=conv_words; i-=state_words;}
    else if(layer==0) {p=ple; width=ple_words; i-=state_words+conv_words;}
    else return;
    p+=i;
    float4 v=src<0?float4{}:load4(p+src*width);
    *reinterpret_cast<float4*>(p+dst*width)=v;
}

template<int Width>
__device__ __forceinline__ void fill_page(BF *base,int src,int dst,int offset,int span) {
    if(offset<256*Width){
        auto p=reinterpret_cast<uint4*>(base+size_t(blockIdx.y)*span*256*Width+offset);
        p[size_t(vmm80::base_page(dst))*256*Width/8]=src<0?uint4{}:p[size_t(vmm80::base_page(src))*256*Width/8];
    }
}

__global__ void page_copy(BF *cache,BF *raw,BF *compressed,int src,int dst,const int *ids,int span,float *scales) {
    int j=(blockIdx.x*256+threadIdx.x)*8;
    if(ids) dst=ids[blockIdx.z];
    if(scales) {
        fill_page<512>(cache,src,dst,j,span);
        fill_page<8>(reinterpret_cast<BF*>(scales),src,dst,j,span);
    } else fill_page<1024>(cache,src,dst,j,span);
    fill_page<raw_width>(raw,src,dst,j,span);
    fill_page<32>(compressed,src,dst,j,span);
}

__global__ void gather_last(float *state,float *outputs,float *inject,int first,int last) {
    int i=(blockIdx.x*256+threadIdx.x)*4;
    *reinterpret_cast<float4*>(state+first*8192+i)=load4(state+last*8192+i);
    if(i<2048) *reinterpret_cast<float4*>(outputs+first*2048+i)=load4(outputs+last*2048+i);
    if(!i) *reinterpret_cast<float4*>(inject+first*4)=load4(inject+last*4);
}

struct Group {
    const int2 *spans;
    int count,width;
};

__global__ void gather_ends(const float *state,const float *y,const float *inj,const int2 *spans,
                            float *compact,float *outputs,float *gates,int n) {
    int j=blockIdx.y,i=(blockIdx.x*256+threadIdx.x)*4,src=j;
    if(j>=n) {
        int2 part=spans[j-n];
        src=n+part.x+part.y-1;
    }
    *reinterpret_cast<float4*>(compact+j*8192+i)=load4(state+src*8192+i);
    if(i<2048) *reinterpret_cast<float4*>(outputs+j*2048+i)=load4(y+src*2048+i);
    if(!i) *reinterpret_cast<float4*>(gates+j*4)=load4(inj+src*4);
}

__global__ void save_ends(const Row *rows,const int2 *spans,const float *x,float *hidden) {
    int j=blockIdx.y,i=(blockIdx.x*256+threadIdx.x)*4;
    int slot=rows[spans[j].x].slot;
    *reinterpret_cast<float4*>(hidden+slot*2048+i)=load4(x+j*2048+i);
}

using Poll=bool(*)(const void*,int);

struct Prefill {
    Poll closed;
    const void *context;
    int interval;
    cudaEvent_t ready{};

    Prefill(Poll poll,const void *job,int rows):closed(poll),context(job),
        interval(rows>=4096?1:rows>=2048?2:rows>=1024?4:8) {
        check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    }
    ~Prefill(){cudaEventDestroy(ready);}

    bool stop(cudaStream_t stream,int layer) {
        if(layer%interval) return false;
        if(layer) check(cudaEventSynchronize(ready));
        if(closed(context,layer)) {
            check(cudaStreamSynchronize(stream));
            return true;
        }
        if(layer) check(cudaEventRecord(ready,stream));
        return false;
    }
};

#ifdef PERENCE_HOPPER
#include "../../perence-h100/kernels/verify_exchange.cuh"
#endif

struct Engine:Device {
#ifdef PERENCE_HOPPER
    hopper::SharedSchedule shared_schedule;
    hopper::SharedBatch shared_batch;
    bool verify_projection{};
    bool verify_output{};
    hopper::H20Verify h20;
    hopper::H20PromptGemm prompt_gemm;
    bool prefix_commit{};
    Graphs<9> commit_plans;
#endif
    PageMemory arena;
    IndexMemory index;
    StateMemory states;
    DraftMemory rings;
    ScratchMemory scratch;
    WorkMemory<vocab,A100Vision::words_per_patch> work;
    size_t peak_mapped{},initial_mapped{};
    Layer layers[40];
    HC final_mix;
    Matrix head;
    const BF *embedding,*key,*value,*qnorm,*knorm,*vnorm,*ple_kernel;
    Row *rows;
    int2 *spans;
    BF *ngrams,*kv,*raw_keys,*keys;
    float *x,*res,*buf,*aux,*mid,*gated,*low,*inj,*y,*ab,*ix,*scores,*routing,*ssm,*conv,*history;
    float *logits,*partial,*hidden;
    int *pages,*freed,*ids,*top,*choice,*tokens;
    void *workspace;
    A100Vision vision;
    A100Draft draft;
    Row *committed;
    BF *taps;
    verification::History<30> transitions;
    float *images,*convolutions,*lexical,*temps,*uniforms;
    int *accepted,*positions;
    Filter *filters;
    unsigned *masks;
    Ranked *ranked;
    draft80::Key *parts;
    int limit,layer_span;
    bool drafting;
    bool graphs;
#ifdef PERENCE_HOPPER
    DecodeExchange exchange;
#endif
    Graphs<32,true> target_plans;
    Graphs<24> draft_plans;

    size_t temp_bytes(size_t rows) const {
        return rows*(46548+(drafting?5120:0))*sizeof(float);
    }

    void arrange(int count) {
        int m=std::min(chunk,((count+255)/256)*256);
        auto *base=static_cast<float*>(scratch.grow(temp_bytes(m)));
        auto *ptr=base;
        auto take=[&](int width) {
            float *out=ptr;
            ptr+=size_t(m)*width;
            return out;
        };
        x=take(2048);
        res=take(8192);
        buf=take(12288);
        aux=take(8192);
        mid=take(8192);
        gated=take(4096);
        low=take(256);
        inj=take(4);
        y=take(2048);
        ab=take(64);
        ix=take(640);
        routing=take(8);
        ids=reinterpret_cast<int*>(take(8));
        top=reinterpret_cast<int*>(take(512));
        if(drafting) taps=reinterpret_cast<BF*>(take(5120));
        if(size_t(ptr-base)*sizeof(float)!=temp_bytes(m))
            throw std::runtime_error("invalid temporary layout");
        record_usage();
    }

    void record_usage() {
        peak_mapped=std::max(peak_mapped,arena.mapped()+index.mapped()+states.mapped()+rings.mapped()+scratch.mapped()+work.mapped()+transitions.mapped());
    }

    void release(int slot) {
        states.release(slot);
        if(drafting) rings.release(slot);
    }

    void setup(bool use_graphs,bool use_draft,bool fp8) {
        for(int i=0;i<40;i++) layers[i]=layer(i);
        std::string prefix="model.language_model.";
        embedding=bf(prefix+"embed_tokens.weight",size_t(vocab)*2048);
        final_mix=hyper(prefix+"hyper_connection_mixer.",false);
        head=matrix("lm_head.weight",vocab,2048);
        prefix+="layers.1.ple.";
        key=bf(prefix+"key_proj.weight",8192*2048);
        value=bf(prefix+"value_proj.weight",2048*2048);
        qnorm=bf(prefix+"norm_query.weight",8192);
        knorm=bf(prefix+"norm_key.weight",8192);
        vnorm=bf(prefix+"norm_conv.weight",8192);
        ple_kernel=bf(prefix+"conv1d.weight",8192*4);
        limit=std::min(chunk,std::max(64,slots*8));
        graphs=use_graphs;
        drafting=use_draft;
        work.init(capacity,chunk,limit,drafting?std::min({slots,64,chunk/8})*8:0);
        images=work.images;
        logits=work.logits;
        vision.init(*this,logits);
        scores=logits;
        workspace=logits;
        parts=alloc<draft80::Key>(limit*draft80::partitions*32);
        if(drafting){
            static_assert(A100Draft::slot_values*sizeof(BF)==(10ull<<20));
            auto *ring=static_cast<BF*>(rings.init(slots));
            draft.init(*this,embedding,head.w,head.scale,ring,logits,parts,limit,head.bf16);
            int count=std::min(slots,64)*8;
            committed=alloc<Row>(count);
            transitions.init(*this,draft.max_batch);
            convolutions=work.convolutions;
            lexical=alloc<float>(count*8192);
            temps=alloc<float>(slots);
            uniforms=alloc<float>(count);
            accepted=alloc<int>(slots);
            positions=alloc<int>(count);
        }
        rows=alloc<Row>(chunk);
        spans=alloc<int2>(slots);
        ngrams=alloc<BF>(chunk*2048);
        pages=alloc<int>(slots*4096);
        freed=alloc<int>(4096);
        kv=static_cast<BF*>(arena.init(capacity/256,fp8));
        layer_span=std::min(capacity/256,64);
        raw_keys=work.raw;
        keys=static_cast<BF*>(index.init(capacity/256));
        ssm=states.init(slots);
        conv=alloc<float>(size_t(slots)*30*conv_words);
        history=alloc<float>(size_t(slots)*ple_words);
#ifdef PERENCE_HOPPER
        const char *project=std::getenv("PERENCE_DFLASH_QKV");
        verify_projection=!project || std::strcmp(project,"0")!=0;
        int sms=0,version=0;
        check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
        check(cublasGetVersion(handle,&version));
        h20=hopper::H20Verify::select(std::getenv("PERENCE_H20_VERIFY"),sms,
                                     head.bf16 && layers[0].gu.block128,version,
                                     !head.bf16 && !layers[0].gu.block128 && !layers[0].qkv.bf16);
        prompt_gemm.init(h20);
        if(drafting) draft.h20_compact=h20.enabled;
        if(h20.map_exchange(use_graphs,drafting,head.bf16!=nullptr))
            exchange.setup(stream,drafting);
        const char *out_flag=std::getenv("PERENCE_DFLASH_OUT");
        verify_output=!out_flag || std::strcmp(out_flag,"0")!=0;
        const char *schedule=std::getenv("PERENCE_MOE_SCHEDULE");
        shared_schedule.configure(schedule ? schedule : (head.bf16 ? "down" : "serial"));
        shared_batch.init(*this,h20.split && shared_schedule.mode==hopper::Schedule::Down,
                          std::getenv("PERENCE_H20_SHARED_BATCH"));
#endif
        scratch.init(temp_bytes(chunk));
        arrange(1);
        hidden=alloc<float>(slots*2048);
        filters=alloc<Filter>(limit);
        masks=alloc<unsigned>(2*limit*(vocab/32));
        ranked=alloc<Ranked>(limit);
        partial=alloc<float>(std::max((vocab+1023)/1024,limit*128));
        choice=alloc<int>(std::max((vocab+1023)/1024,limit*128));
        tokens=alloc<int>(limit);
        int first=0;
        map(0,&first,nullptr,1);
        arena.release(&first,1);
        index.release(&first,1);
        release(0);
        initial_mapped=peak_mapped;
        total_bytes+=initial_mapped;
        check(cudaMemsetAsync(hidden,0,slots*2048*4,stream));
        check(cudaMemsetAsync(conv,0,size_t(slots)*30*conv_words*4,stream));
        check(cudaMemsetAsync(history,0,size_t(slots)*ple_words*4,stream));
        check(cudaStreamSynchronize(stream));
    }

    void map(int slot,const int *ids,int *mapped,int count) {
        work.pages(ids,count);
        arena.acquire(ids,mapped,count);
        index.acquire(ids,nullptr,count);
        acquire(slot);
    }

    void acquire(int slot) {
        constexpr size_t size=30*state_words;
        if(states.acquire(slot)) check(cudaMemsetAsync(ssm+slot*size,0,size*sizeof(float),stream));
        if(drafting && rings.acquire(slot)) {
            constexpr auto words=A100Draft::slot_values;
            check(cudaMemsetAsync(draft.ring+slot*words,0,words*sizeof(BF),stream));
        }
        record_usage();
    }

    void mix(const HC &h,int m,const float *previous,int start=0,bool packed=false,
             q4::experts::Reduction pending={},bool pipeline=false,BF *tap=nullptr,int *ready=nullptr) {
        float *r=packed?mid:res+start*8192,*g=packed?ab:inj+start*4;
        bool single=head.bf16!=nullptr,wide=false;
#ifdef PERENCE_HOPPER
        // Both the FP32 mixer result and its BF16 copy must stay live for
        // per-row quantization and the side projection, respectively.
        single=single || h20.row;
        wide=h20.enabled || h20.row;
        pipeline=pipeline || h20.link_mix(m,h.inject!=nullptr);
#endif
        if(a100_mix(stream,r,h.norm,h.down,h.up,h.inject,aux,low,buf,g,x,m,bf_input,previous,pending,
                    single,pipeline,tap,ready)) return;
        a100_mix_prompt(*this,r,h.norm,h.down,h.up,h.inject,aux,low,buf,g,x,m,previous,pending,wide);
    }

    void ple(int batch,int len,int tail,bool verify,Group pack) {
        int n=batch*len,m=n+tail;
        if(!a100_bf_packed(stream,ngrams,key,buf,m,8192,2048)) gemm_bf(ngrams,key,buf,m,8192,2048);
        if(!a100_bf_packed(stream,ngrams,value,y,m,2048,2048)) gemm_bf(ngrams,value,y,m,2048,2048);
        ple_gate<<<dim3(4,m),256,0,stream>>>(res,buf,y,qnorm,knorm,vnorm,aux,mid);
        if(batch) launch_ple(stream,rows,batch,len,aux,mid,ple_kernel,history,res,verify?lexical:nullptr);
        if(tail) launch_ple(stream,rows+n,std::max(1,pack.count),tail,
            aux+n*8192,mid+n*8192,ple_kernel,history,res+n*8192,nullptr,pack.spans,pack.width);
    }

#ifdef PERENCE_HOPPER
    // The prompt mix already produced a packed copy for the side projection.
    // Keep QKV and O in BF16 at the two existing rounding boundaries. Neither
    // activation escapes this layer. GDN state and the residual stay FP32.
    void prompt_block(const Layer &l,int layer,int batch,int len,int tail,int width,int stride,
                      int bytes,int span) {
        int m=batch*len+tail;
        auto *raw=reinterpret_cast<BF*>(buf);
        check(prompt_gemm.run(handle,stream,workspace,bf_input+256*m,l.qkv.bf16,raw,m,l.qkv.n,2048));
        if(layer%4==3) {
            size_t first=size_t(layer/4)*layer_span*256;
            auto run=[&](auto cache){
                qkv_store<<<dim3(18,m),128,0,stream>>>(rows,pages,raw,l.qn,l.kn,aux,cache);
                auto *index_raw=raw_keys+first*raw_width;
                auto *index_blocks=keys+first*32;
                if(tail) {
                    int n=batch*len;
                    if(n) launch_index(stream,rows,pages,ix,l.iqn,l.ikn,index_raw,index_blocks,
                                       n,len,stride,scores,top,width);
                    // Keep len=0 for the indexer. Only attention can reuse KV
                    // across four queries in the same uniform prompt span.
                    launch_index(stream,rows+n,pages,ix+n*width,l.iqn,l.ikn,index_raw,index_blocks,
                                 tail,span==tail?tail:0,stride,scores,top+n*512,width);
                    return hopper::packed_qsa(stream,rows,pages,raw,aux,cache,top,bf_input,n,tail,
                                               span,bytes,gated,scores);
                }
                launch_index(stream,rows,pages,ix,l.iqn,l.ikn,index_raw,index_blocks,m,m,stride,scores,top,width);
                sparse80::grouped<true,4><<<m*2,128,bytes,stream>>>(rows,pages,raw,aux,cache,top,bf_input,nullptr);
            };
            if(arena.scales()) run(hopper::History{reinterpret_cast<int8_t*>(kv)+first*1024,arena.scales()+first*4});
            else run(kv+first*1024);
        } else {
            int j=layer-layer/4;
            float *memory=ssm+size_t(j)*state_words,*cv=conv+size_t(j)*slots*conv_words;
            int n=tail?batch*len:0;
            if(n) {
                hopper::expand_verify<<<n*12,256,0,stream>>>(raw,gated);
                transitions.trace(stream,rows,batch,len,gated,l.conv,cv,aux,
                    convolutions+size_t(j)*n*8192,ab,l.decay,l.dt,memory,mid,j);
            }
            hopper::packed_gdn<30>(stream,rows+n,(m-n)/span,span,raw+n*12288,ab+n*64,
                l.decay,l.dt,l.conv,cv,memory,aux+n*8192,mid+n*4096,workspace);
            hopper::delta_pack_rows<<<dim3(8,m),128,0,stream>>>(mid,raw,l.norm,bf_input);
        }
        packed_residual(l,m);
    }

    bool parallel_experts(const Layer &l,int m) const {
        return l.gu.block128 && l.shared_gu.bf16 && l.shared_down.bf16 && shared_batch.use(m);
    }

    void packed_residual(const Layer &l,int m) {
        auto *out=reinterpret_cast<BF*>(y);
        check(prompt_gemm.run(handle,stream,workspace,bf_input,l.out.bf16,out,m,2048,4096));
        const auto &h=l.mlp;
        // On this path the router, shared expert and input quantizer
        // all read the BF16 copy. The FP32 copy would have no consumer.
        a100_mix_prompt<true>(*this,res,h.norm,h.down,h.up,h.inject,aux,low,buf,inj,x,m,out,{},
                              h20.enabled || h20.row,parallel_experts(l,m));
    }

    // Above the small-kernel cutoff the mix and side projection already
    // share a BF16 input. Stage QKV in the idle 8192-float auxiliary rows,
    // then expand once for the unchanged attention and state kernels.
    void wide_block(const Layer &l,int layer,int batch,int len,int stride,bool verify,bool window) {
        int m=batch*len;
        auto *qkv=reinterpret_cast<BF*>(aux);
        check(hopper::prompt_project(handle,bf_input+256*m,l.qkv.bf16,qkv,m,l.qkv.n,2048));
        hopper::expand_verify<<<m*l.qkv.n/1024,256,0,stream>>>(qkv,buf);
        if(layer%4==3) {
            attention(l,layer/4,m,len,0,stride,{},true,window);
        } else {
            gdn_state(l,layer-layer/4,batch,len,0,verify,{},false);
            hopper::delta_pack_rows<<<dim3(8,m),128,0,stream>>>(mid,buf,l.norm,bf_input);
        }
        packed_residual(l,m);
    }

    // BF16 rows, 2048 outputs each. The two batches read disjoint halves
    // of each 4096-wide weight row. Keep their FP32 results in mid so
    // the following residual norm can reduce them before BF16 rounding.
    void out_parts(const BF *w,int m=1,bool linked=false) {
        if(linked && m>=1 && m<=4 && h20.split) {
            check(hopper::project_out4(stream,bf_input,w,mid,m));
            return;
        }
        constexpr int n=2048,k=2048;
        const float alpha=1.f,beta=0.f;
        check(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,
              &alpha,w,CUDA_R_16BF,2*k,k,bf_input,CUDA_R_16BF,m==1?k:2*k,k,
              &beta,mid,CUDA_R_32F,n,n*m,2,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
#endif

    void gdn_state(const Layer &l,int j,int batch,int len,int tail,bool verify,Group pack,bool linked) {
        int n=batch*len;
        float *memory=ssm+size_t(j)*state_words;
        float *cv=conv+size_t(j)*slots*conv_words;
        if(verify) {
            transitions.trace(stream,rows,batch,len,buf,l.conv,cv,aux,
                convolutions+size_t(j)*n*8192,ab,l.decay,l.dt,memory,mid,j,linked);
#ifdef PERENCE_HOPPER
        } else if(n+tail==1 && batch==1 &&
                  ((h20.split && l.qkv.bf16 && l.out.bf16) ||
                   (linked && h20.row && !l.qkv.bf16 && !l.out.bf16))) {
            check(hopper::decode_gdn<30>(stream,rows,buf,l.conv,cv,aux,ab,l.decay,l.dt,memory,mid));
#endif
        } else if(batch) {
            fast_gdn<30>(stream,rows,batch,len,buf,l.conv,cv,aux,ab,l.decay,l.dt,memory,mid,workspace);
        }
        if(pack.count) {
#ifdef PERENCE_HOPPER
            packed_conv(stream,rows+n,pack.spans,pack.count,pack.width,buf+n*12288,l.conv,cv,aux+n*8192);
#else
            conv_gate<true><<<dim3(32,pack.count),256,0,stream>>>(rows+n,0,buf+n*12288,l.conv,cv,aux+n*8192,nullptr,pack.spans);
#endif
            packed_delta<30>(stream,rows+n,pack.spans,pack.count,pack.width,aux+n*8192,ab+n*64,l.decay,l.dt,
                memory,mid+n*4096,workspace);
        } else if(tail) {
            fast_gdn<30>(stream,rows+n,1,tail,buf+n*12288,l.conv,cv,aux+n*8192,ab+n*64,
                l.decay,l.dt,memory,mid+n*4096,workspace);
        }
    }

    void gdn(const Layer &l,int j,int batch,int len,int tail,bool verify,Group pack,
             bool packed_out,bool linked) {
        int m=batch*len+tail;
        gdn_state(l,j,batch,len,tail,verify,pack,linked);
#ifdef PERENCE_HOPPER
        if(packed_out) {
            if(linked) check(hopper::linked_pack(stream,mid,buf,l.norm,bf_input,m));
            else hopper::delta_pack_rows<<<dim3(8,m),128,0,stream>>>(mid,buf,l.norm,bf_input);
            if(h20.split) out_parts(l.out.bf16,m,linked);
            else gemm_bf(bf_input,l.out.bf16,y,m,l.out.n,l.out.k);
            return;
        }
        if(m==1 && l.out.bf16) {
            if(h20.split) check(hopper::linked_pack(stream,mid,buf,l.norm,bf_input,1));
            else hopper::delta_pack<<<8,128,0,stream>>>(mid,buf,l.norm,bf_input);
            out_parts(l.out.bf16,1,h20.split);
            return;
        }
        if(!l.out.bf16) {
            if(h20.row_gate(m,linked)) check(hopper::linked_gate(stream,mid,buf,l.norm,xq,xs));
            else hopper::gate_quant<<<m,1024,0,stream>>>(mid,buf,l.norm,xq,xs);
            check(q4::linear_q(stream,xq,xs,l.out.w,l.out.scale,y,m,l.out.n,l.out.k));
            return;
        }
#endif
        delta_norm<<<dim3(8,m),128,0,stream>>>(mid,buf,l.norm,gated);
        linear(gated,l.out,y,m);
    }

    void attention(const Layer &l,int j,int m,int len,int tail,int stride,Group pack,bool packed_out,bool window) {
        size_t first=size_t(j)*layer_span*256;
#ifdef PERENCE_HOPPER
        if(arena.scales()) {
            hopper::History cache{reinterpret_cast<int8_t*>(kv)+first*1024,arena.scales()+first*4};
            return attend(l,j,m,len,tail,stride,pack,cache,packed_out,window);
        }
#endif
        attend(l,j,m,len,tail,stride,pack,kv+first*1024,packed_out,window);
    }

    template<class Cache>
    void attend(const Layer &l,int j,int m,int len,int tail,int stride,Group pack,Cache cache,
                bool packed_out,bool window) {
        BF *raw=raw_keys+size_t(j)*layer_span*256*raw_width;
        BF *blocks=keys+size_t(j)*layer_span*256*32;
#ifdef PERENCE_HOPPER
        if(window && stride>512) {
            sparse80::save_indexed<<<dim3(23,m),128,0,stream>>>(rows,pages,buf,l.qn,l.kn,aux,cache,
                                           ix,l.iqn,l.ikn,raw,blocks,len);
            select_index(stream,rows,pages,ix,blocks,m,len,stride,scores,top);
            if(packed_out || (m==1 && l.out.bf16))
                return check(sparse80::indexed_verify<2>(stream,rows,pages,buf,aux,cache,top,bf_input,m,scores));
            return check(sparse80::indexed_verify<2>(stream,rows,pages,buf,aux,cache,top,gated,m,scores));
        }
        if(!tail && len>0 && len<=8 && stride<=512 && m<=512) {
            if(window && !packed_out && ((h20.row && !l.out.bf16) || (h20.enabled && m>len && l.out.bf16)))
                return check(sparse80::project_short(stream,rows,pages,buf,l.qn,l.kn,aux,
                            cache,ix,l.ikn,raw,blocks,gated,m,scores,len));
            if(window && h20.split && (packed_out || (m==1 && l.out.bf16)))
                return check(sparse80::project_short(stream,rows,pages,buf,l.qn,l.kn,aux,
                            cache,ix,l.ikn,raw,blocks,bf_input,m,scores,len));
            save_heads<<<dim3(19,m),128,0,stream>>>(rows,pages,buf,l.qn,l.kn,aux,cache,ix,l.ikn,raw,blocks,len);
            if constexpr(std::is_pointer_v<Cache>) {
                if(window && (packed_out || (m==1 && l.out.bf16)))
                    return check(sparse80::short_verify(stream,rows,pages,buf,aux,cache,bf_input,m,scores));
            }
            // short_attention uses exactly four partitions for these row counts.
            if(packed_out || (m==1 && l.out.bf16))
                return sparse80::split_grouped(stream,rows,pages,buf,aux,cache,top,bf_input,m,scores,4);
            return sparse80::short_attention(stream,rows,pages,buf,aux,cache,top,gated,m,scores);
        }
#endif
        qkv_store<<<dim3(18,m),128,0,stream>>>(rows,pages,buf,l.qn,l.kn,aux,cache);
        int width=index_width(m,stride);
        auto run=[&](int i,int count,int length) {
            int span=length?stride:512;
            launch_index(stream,rows+i,pages,ix+i*width,l.iqn,l.ikn,raw,blocks,count,length,span,scores,top+i*512,width);
#ifdef PERENCE_HOPPER
            // A packed verifier always has one untiled request and no tail.
            // Keep launch_attention's 32-way sparse split and its merge order.
            if(packed_out || (m==1 && l.out.bf16))
                return sparse80::split_grouped(stream,rows,pages,buf,aux,cache,top,bf_input,m,scores,span<=512?4:0);
#endif
            if(span<=512 && count<=1024)
                sparse80::short_attention(stream,rows+i,pages,buf+i*9216,aux+i*4096,cache,top+i*512,
                                          gated+i*4096,count,scores);
            else {
                int group=std::max(length,1);
#ifdef PERENCE_HOPPER
                // The index compressor still needs len=0 for variable spans.
                // Only the attention kernel can share loads within a uniform pack.
                if constexpr(std::is_pointer_v<Cache>)
                    if(!length) group=h20.packed_attention(count,pack.count,pack.width);
#endif
                launch_attention(stream,rows+i,pages,buf+i*9216,aux+i*4096,cache,top+i*512,
                                 gated+i*4096,count,group,span,scores);
            }
        };
        if(m>tail) run(0,m-tail,len);
        if(tail) run(m-tail,tail,pack.count?0:tail);
    }

    void moe(const Layer &l,int m,q4::experts::Reduction *pending,[[maybe_unused]] bool verify_single=false,
             [[maybe_unused]] bool packed_out=false,[[maybe_unused]] bool route_four=false,
             [[maybe_unused]] bool row_route=false) {
        auto *row_q=xq;
        q4::Routes dispatch{ids};
#ifdef PERENCE_HOPPER
        const bool native_row=h20.row && !l.gu.block128 && !l.shared_gu.bf16;
        dispatch.h20_prefill=native_row && hopper::experts::compact_prompt(m);
        dispatch.h20_batch=native_row || (h20.enabled && l.gu.block128 && l.shared_gu.bf16);
        auto ws=hopper::experts::layout(workspace,m,l.gu.block128 || dispatch.h20_prefill,dispatch.h20_batch);
        if(l.shared_gu.bf16) {
            // The final m rows of terms are reserved for shared Down. Routed
            // activation packing, sorting and Down never overlap this range.
            auto *out=ws.terms+size_t(m)*8*2048;
            if(m==1 && l.out.bf16 && l.gu.block128 && shared_schedule.mode==hopper::Schedule::Down) {
                // Keep the input alive until all 96 projection CTAs have read it.
                // Two more CTAs produce block activations and the shared gate.
                auto *input=bf_input+256;
                auto *activation=input+2048;
                auto kernel=h20.enabled?hopper::shared_single<true>:hopper::shared_single<false>;
                check(hopper::dependent(stream,98,512,0,kernel,
                    input,l.router,l.shared_gu.bf16,low,activation,ws,x,l.shared,ab,routing));
                dispatch.prepared=true;
                // The MLP HC has consumed all 16 x 264 partials in buf.
                dispatch.warp_mid=buf;
                dispatch.extra={nullptr,nullptr,l.shared_down.bf16,activation};
            } else if(m<=32) {
                dispatch.verify4_grouped=shared_schedule.use_grouped(m,verify_single,
                    head.bf16 && l.out.bf16 && l.gu.block128 && l.shared_down.bf16);
                if(h20.enabled && packed_out && l.gu.block128 && l.shared_down.bf16 &&
                   shared_schedule.mode==hopper::Schedule::Down) {
                    auto *input=bf_input+256*m;
                    auto *activation=input+2048*m;
                    if(route_four) {
                        check(hopper::project_route_four(stream,input,l.router,l.shared_gu.bf16,low,
                                                        activation,ws,x,l.shared,ab,routing));
                        dispatch.h20_verify4=true;
                        dispatch.prepared=true;
                    } else check(hopper::project_verify(stream,input,l.router,l.shared_gu.bf16,low,activation,m));
                    dispatch.extra={nullptr,nullptr,l.shared_down.bf16,activation};
                } else hopper::schedule_decode(shared_schedule,stream,dispatch,x,l.router,
                    l.shared_gu.bf16,l.shared_down.bf16,low,bf_input,out,m);
            } else if(parallel_experts(l,m)) {
                shared_batch.launch(*this,dispatch,ws,l,x,low,buf,out,routing,ab,ids);
            } else {
                // mix supplied packed BF16 input at offset m*256. Consume it
                // before reusing the same allocation for the SwiGLU output.
                a100_project(*this,x,l.router,low,m,256);
                gemm_bf(bf_input+256*m,l.shared_gu.bf16,buf,m,1024,2048);
                hopper::shared_prefill<<<m*2,256,0,stream>>>(buf,low,bf_input);
                gemm_bf(bf_input,l.shared_down.bf16,out,m,2048,512);
            }
            dispatch.bf16_shared=true;
            row_q=nullptr;
        } else if(row_route) {
            check(hopper::route_rows(stream,bf_input+256*m,l.router,low,ws,x,l.shared,ab,routing,row_q,xs));
            dispatch.prepared=true;
        } else {
            a100_project(*this,x,l.router,low,m,256);
        }
        dispatch.h20_row=native_row && hopper::experts::warp_rows(m);
        if(!dispatch.input_ready && !dispatch.prepared)
            dispatch.prepared=hopper::route_plan(stream,low,routing,x,l.shared,ab,row_q,xs,
                                                ws,l.gu.block128,dispatch.h20_row);
        if(l.gu.block128) dispatch.block_input=x;
        if(!dispatch.input_ready && !dispatch.prepared)
#else
        a100_project(*this,x,l.router,low,m,256);
#endif
        router<<<a100_route_grid(m),256,0,stream>>>(low,ids,routing,x,l.shared,ab,row_q,xs);
        check(q4::run_experts(stream,xq,xs,dispatch,routing,l.gu.w,l.gu.scale,l.down.w,l.down.scale,
            y,m,workspace,l.shared_gu.w,l.shared_gu.scale,l.shared_down.w,l.shared_down.scale,ab,pending));
    }

    bool forward(int batch,int len,int tail,int stride,int outputs,int mode,Group pack,Prefill *probe=nullptr,bool window=false) {
        int n=batch*len,m=n+tail;
        bool verify=mode&8,feed=mode&4;
        q4::experts::Reduction pending{};
#ifdef PERENCE_HOPPER
        const bool prompt=h20.pack_prompt(batch,len,tail,pack.count,verify) && workspace;
        const bool wide=verify_output && h20.wide_projection(batch,len,tail,pack.count,verify);
        const int packed_width=workspace && (!n || verify) ? h20.prompt_span(n,tail,pack.count,pack.width) : 0;
        const bool dense=prompt || packed_width;
        const int bytes=dense && stride<=512 ? (arena.scales() ? sparse80::short_bytes<hopper::History,BF>()
                                                  : sparse80::short_bytes<BF*,BF>()) : 0;
        if(exchange.use(m,tail,outputs,mode,batch)) {
            decode_embeddings<<<dim3(9,m),256,0,stream>>>(exchange.mapped,embedding,images,rows,ngrams,res);
        } else
#endif
            embeddings<<<dim3(8,m),256,0,stream>>>(rows,embedding,images,res);
        for(int i=0;i<40;i++){
            if(probe && probe->stop(stream,i)) return false;
            const auto &l=layers[i];
            if(i==1) {
                hc_add<<<dim3(8,m),256,0,stream>>>(res,y,inj);
                ple(batch,len,tail,verify,pack);
            }
            bool sparse=i%4==3;
            int width=sparse?index_width(m,stride):64;
            auto side=sparse?l.index+(640-width)*2048:l.ab;
            auto output=sparse?ix:ab;
            bool tap=(verify || feed) && i>=20 && i<=36 && i%4==0;
            // At layer entry x is the mix of the preceding layer's output (19,23,27,31,35).
            bool pipeline=false;
#ifdef PERENCE_HOPPER
            bool fused=verify_projection && verify && batch==1 && !tail && !pack.count && m>=2 && m<=4 && l.qkv.bf16;
            pipeline=fused && h20.enabled;
#endif
            mix(l.attn,m,i<2?nullptr:y,0,false,pending,pipeline,pipeline && tap?taps+(i/4-5)*2048:nullptr);
            if(tap && l.qkv.bf16 && !pipeline) save_tap<<<dim3(2,m),256,0,stream>>>(x,taps,i/4-5);
#ifdef PERENCE_HOPPER
            if(pipeline || (m==1 && h20.enabled && l.qkv.bf16)) {
                check(hopper::verify_pipeline(stream,bf_input+256*m,l.qkv.bf16,side,buf,output,m,l.qkv.n,width));
            } else if(fused) {
                hopper::verify_qkv<<<(l.qkv.n+width)/8,256,0,stream>>>(
                    bf_input+256*m,l.qkv.bf16,side,buf,output,m,l.qkv.n,width);
            } else if(m==1 && l.qkv.bf16) {
                int grid=(l.qkv.n+width)/8;
                auto qkv=sparse?hopper::decode_qkv<9216>:hopper::decode_qkv<12288>;
                check(hopper::dependent(stream,dim3(grid),dim3(256),0,qkv,
                    bf_input+256,l.qkv.bf16,side,buf,output));
            } else
#endif
            if(l.qkv.bf16) {
                // The side projection consumes mix's BF16 scratch. Run it first.
                a100_project(*this,x,side,output,m,width);
#ifdef PERENCE_HOPPER
                round_bf16<<<(m*width+255)/256,256,0,stream>>>(output,m*width);
                if(wide && l.out.bf16) {
                    wide_block(l,i,batch,len,stride,verify,window);
                    moe(l,m,i>0 && i<39 ? &pending : nullptr);
                    continue;
                }
                if(l.out.bf16 && (sparse ? bytes!=0 : (prompt || packed_width))) {
                    prompt_block(l,i,batch,len,tail,width,stride,bytes,prompt?m:packed_width);
                    moe(l,m,i>0 && i<39 ? &pending : nullptr);
                    continue;
                }
                // mix already packed these rows for the side projection.
                if(h20.batch_projection(m,l.qkv.n,l.qkv.k))
                    hopper::batch_project(stream,bf_input+256*m,l.qkv.bf16,buf,m,l.qkv.n);
                else
#endif
                    linear(x,l.qkv,buf,m);
            } else if(hc80::combined_projection(m,width)) {
                auto *saved=tap?taps+2048*(i/4-5):nullptr;
#ifdef PERENCE_HOPPER
                if(h20.row && (m==1 || m==4))
                    check(hc80::linked_side(stream,x,bf_input+256*m,side,output,xq,xs,saved,m,width));
                else
#endif
                    hc80::project_quant(stream,x,bf_input+256*m,side,output,xq,xs,saved,m,width);
#ifdef PERENCE_HOPPER
                pipeline=h20.row_gdn(m,batch,tail,pack.count,verify,sparse,l.out.bf16!=nullptr);
                if(pipeline) check(hopper::row_qkv(stream,xq,xs,l.qkv.w,l.qkv.scale,buf,m));
                else
#endif
                    check(q4::linear_q(stream,xq,xs,l.qkv.w,l.qkv.scale,buf,m,l.qkv.n,2048));
            } else {
                if(tap) save_tap<<<dim3(2,m),256,0,stream>>>(x,taps,i/4-5);
                linear(x,l.qkv,buf,m);
                a100_project(*this,x,side,output,m,width);
            }
            bool packed_out=false,route_four=false;
#ifdef PERENCE_HOPPER
            // A single predicate controls the producer, GEMM and residual.
            packed_out=verify_output && verify && batch==1 && !tail && !pack.count
                && l.out.bf16 && h20.packed_rows(m,sparse,stride);
#endif
            if(sparse) {
                attention(l,i/4,m,len,tail,stride,pack,packed_out,window);
#ifdef PERENCE_HOPPER
                if(packed_out && h20.split) out_parts(l.out.bf16,m,pipeline);
                else if(packed_out) gemm_bf(bf_input,l.out.bf16,y,m,l.out.n,l.out.k);
                else if(m==1 && l.out.bf16) out_parts(l.out.bf16,1,h20.split);
                else
#endif
                linear(gated,l.out,y,m);
            } else gdn(l,i-i/4,batch,len,tail,verify,pack,packed_out,pipeline && (packed_out || !l.qkv.bf16));
            int *row_ready=nullptr;
#ifdef PERENCE_HOPPER
            if(h20.row && (m==1 || m==4) && !l.gu.block128 && !l.shared_gu.bf16 &&
               !l.out.bf16 && l.mlp.inject)
                row_ready=&hopper::experts::layout(workspace,m,false).tiles[0].x;
            // Reduce the output projection and round once at its only consumer.
            if(packed_out) {
                auto &h=l.mlp;
                if(pipeline && h20.split)
                    check(hc80::linked_out_norm(stream,res,h.norm,aux,bf_input,mid,inj,m));
                else if(h20.split)
                    hc80::norm<true,false,0,false,true><<<dim3(4,m),512,0,stream>>>(
                        res,h.norm,aux,bf_input,mid,inj);
                else
                    hc80::norm<true,false,0,false,false,true><<<dim3(4,m),512,0,stream>>>(
                        res,h.norm,aux,bf_input,y,inj);
                if(h20.enabled) {
                    route_four=shared_schedule.use_grouped(m,true,l.gu.block128 && l.shared_gu.bf16 && l.shared_down.bf16);
                    auto *ready=route_four?&hopper::experts::layout(workspace,m,true).tiles[0].x:nullptr;
                    hc80::verify_links(stream,h.down,h.up,h.inject,aux,buf,inj,x,m,bf_input,nullptr,ready);
                } else hc80::apply<false>(stream,h.down,h.up,h.inject,aux,buf,inj,x,m,bf_input);
            } else if(m==1 && l.out.bf16) {
                auto &h=l.mlp;
                if(h20.split) check(hc80::linked_out_norm(stream,res,h.norm,aux,bf_input,mid,inj,1));
                else hc80::norm<true,false,0,false,true><<<4,512,0,stream>>>(res,h.norm,aux,bf_input,mid,inj);
                auto *ready=l.shared_gu.bf16 && l.gu.block128 && shared_schedule.mode==hopper::Schedule::Down
                    ? &hopper::experts::layout(workspace,1,true).tiles[0].x : nullptr;
                if(h20.enabled) hc80::one_link(stream,h.down,h.up,h.inject,aux,buf,inj,x,bf_input,ready);
                else hc80::single(stream,h.down,h.up,h.inject,aux,buf,inj,x,bf_input,ready);
            } else
#endif
            mix(l.mlp,m,y,0,false,{},false,nullptr,row_ready);
            moe(l,m,i>0 && i<39 ? &pending : nullptr,verify && batch==1 && !tail && !pack.count,
                packed_out,route_four,row_ready!=nullptr);
        }
        if(feed) {
            for(int i=tail?n:0;i<m;i+=2048) check(draft.ingest(*this,rows+i,taps+size_t(i)*10240,std::min(m-i,2048)));
        }
        if(probe && probe->stop(stream,40)) return false;
        if(!outputs && !(mode&16)) return true;
        if(pack.count && (mode&80)) {
            gather_ends<<<dim3(8,n+pack.count),256,0,stream>>>(res,y,inj,pack.spans,mid,gated,ab,n);
            mix(final_mix,n+pack.count,gated,0,true);
            if(mode&16) save_ends<<<dim3(2,pack.count),256,0,stream>>>(rows+n,pack.spans,x+n*2048,hidden);
        } else if(tail && (mode&80)) {
            if(tail>1) gather_last<<<8,256,0,stream>>>(res,y,inj,n,m-1);
            mix(final_mix,n+1,y);
        } else {
            int count=std::max(outputs,1);
            mix(final_mix,count,y+(n-count)*2048,n-count);
        }
        int *pick=tokens;
#ifdef PERENCE_HOPPER
        // The sparse BF16 and native FP8 heads must use the same result
        // buffer as the input staging decision. Cached readouts never map.
        pick=exchange.output(tokens,m,tail,outputs,mode,batch);
        // Only the verifier's greedy readout can discard the full logits.
        // The last mix packed all outputs into bf_input at offset 256*m.
        if(head.bf16 && verify && (mode&3)==1 && batch==1 && !tail && !pack.count &&
           m==outputs && (m==3 || m==4)) {
            if(h20.enabled && m==4)
                hopper::verify_head4<<<vocab/8,128,0,stream>>>(bf_input+256*m,head.bf16,logits,vocab);
            else if(h20.enabled)
                check(hopper::project_short_head(stream,bf_input+256*m,head.bf16,logits,m,vocab));
            else hc80::run<2048,8>(stream,bf_input+256*m,head.bf16,logits,m,vocab);
            greedy_bf16_rows(stream,logits,partial,choice,pick,m);
            return true;
        }
#endif
        if(outputs) readout(x,outputs,mode,m==1 && !tail && !pack.count,pick);
        return true;
    }

    void readout(const float *values,int outputs,int mode,bool packed,int *pick) {
#ifndef PERENCE_HOPPER
        if((mode&3)==1 && outputs>8) {
            check(q4::quantize(stream,values,xq,xs,outputs,2048));
            check(a100_greedy_q(stream,xq,xs,head.w,head.scale,logits,pick,outputs));
            return;
        }
#endif
#ifdef PERENCE_HOPPER
        // Cached prefix readout and multi-row prefill have no such scratch guarantee.
        if(packed && outputs==1 && head.bf16) {
            if(h20.enabled) check(hopper::project_short_head(stream,bf_input+256,head.bf16,logits,1,vocab));
            else hc80::run<2048,8>(stream,bf_input+256,head.bf16,logits,1,vocab);
            if((mode&3)==1) {
                constexpr int tiles=(vocab+1023)/1024;
                max_word_bf16<1><<<tiles,256,0,stream>>>(reinterpret_cast<float4*>(logits),partial,choice);
                max_word<<<1,256,0,stream>>>(partial,choice,tiles,nullptr,pick);
            } else round_bf16<<<vocab/256,256,0,stream>>>(logits,vocab);
            return;
        }
        // For large greedy batches the only consumer is argmax. Round
        // there, avoiding a second full-vocabulary write and reread.
        if(h20.enabled && head.bf16 && (mode&3)==1 && hopper::H20Verify::wide_rows(outputs)) {
            gemm(values,head.bf16,logits,outputs,head.n,head.k);
            greedy_bf16_rows(stream,logits,partial,choice,pick,outputs);
            return;
        }
        if(head.bf16 && h20.batch_projection(outputs,head.n,head.k)) {
            to_bf16<<<outputs*2,256,0,stream>>>(values,bf_input,outputs*2048);
            hopper::batch_project(stream,bf_input,head.bf16,logits,outputs,head.n);
        } else
#endif
            linear(values,head,logits,outputs);
        if((mode&3)==1) {
            max_word<<<dim3(128,outputs),256,0,stream>>>(logits,nullptr,vocab,partial,choice);
            max_word<<<dim3(1,outputs),256,0,stream>>>(partial,choice,128,nullptr,pick);
        }
    }

    void execute(const Row *input,const BF *ng,int batch,int len,int tail,int outputs,int mode,void *result,Poll poll,const void *job) {
        int n=batch*len,m=n+tail;
        if(tail<0 || (tail && !(mode&136))) throw std::runtime_error("invalid prompt tail");
        if(m<=0 || m>chunk || outputs>m || outputs>limit || ((mode&64) && !tail)) throw std::runtime_error("invalid batch");
        arrange(m);
        Group pack{};
        int2 parts[64];
        if(mode&128) {
            pack.spans=spans;
            for(int i=n;i<m;) {
                int end=i+1;
                while(end<m && input[end].slot==input[i].slot) ++end;
                if(pack.count>=std::min(slots,64) || input[end-1].pos>=2048)
                    throw std::runtime_error("invalid prompt group");
                pack.width=std::max(pack.width,end-i);
                parts[pack.count++]={i-n,end-i};
                i=end;
            }
            if(pack.count<2 || (batch>0)!=bool(mode&8)) throw std::runtime_error("invalid group size");
            check(cudaMemcpyAsync(spans,parts,pack.count*sizeof(int2),cudaMemcpyHostToDevice,stream));
        } else if(!batch) throw std::runtime_error("missing batch");
        if((mode&12) && !drafting) throw std::runtime_error("DFlash2 disabled");
        if((mode&8) && (len<2 || len>8 || batch<1 || batch>64 || batch>draft.max_batch || outputs!=n+((mode&64)?std::max(1,pack.count):0) || (!tail && (mode&20))))
            throw std::runtime_error("invalid verification");
        if((mode&32) || (!tail && (mode&16))) {
            if(batch!=1 || outputs>1 || input[0].slot<0 || input[0].slot>=slots)
                throw std::runtime_error("invalid prefix cache request");
            if(mode&32) {
                if(len!=1 || outputs!=1 || (mode&28)) throw std::runtime_error("invalid prefix readout");
                readout(hidden+input[0].slot*2048,1,mode,false,tokens);
                return complete(result,outputs,mode);
            }
        }
        int max_pos=0;
        int min_pos=2052;
        for(int i=0;i<m;i++) {
            int count=input[i].pos+1;
            max_pos=std::max(max_pos,count);
            min_pos=std::min(min_pos,count);
        }
        int stride=512;
#ifdef PERENCE_HOPPER
        if(len>=256 && max_pos/4>8192) stride=((max_pos/4+4095)/4096)*4096;
        else
#endif
            while(stride<max_pos/4) stride*=2;
        stride=std::min({stride,capacity/4,1<<18});
        work.forward(m,stride,outputs,(mode&8)?n:0);
        if(drafting) check(transitions.begin(stream,input,(mode&8)?batch:0,len,ssm));
        record_usage();
#ifdef PERENCE_HOPPER
        const bool direct=exchange.use(m,tail,outputs,mode,batch);
        if(direct) {
            exchange.stage(input,ng,m);
        } else
#endif
        {
            check(cudaMemcpyAsync(rows,input,m*sizeof(Row),cudaMemcpyHostToDevice,stream));
            check(cudaMemcpyAsync(ngrams,ng,m*4096,cudaMemcpyHostToDevice,stream));
        }
        bool window=false;
#ifdef PERENCE_HOPPER
        // A tail can change arrange()'s scratch offsets. Never capture it
        // in a graph keyed only by verification and accepted lengths.
        prefix_commit=h20.commit_prefix(batch,len,tail,mode&8);
        window=(h20.enabled || h20.row) && (len==1 || ((mode&8) && verify_output))
            && (sparse80::verify_window(batch,len,tail,max_pos) ||
                sparse80::batch_window(batch,len,tail,min_pos,max_pos) ||
                sparse80::indexed_window(batch,len,tail,max_pos));
#endif
        if(job) {
            Prefill probe(poll,job,len);
            if(!forward(batch,len,tail,stride,outputs,mode,pack,&probe,window)) return;
        } else if(graphs && !pack.count && (m<=64 || (mode&8) || (batch==1 && len%128==0))) {
            uint64_t id=(((uint64_t(batch)*16384+len)*8192+tail)*524288+stride)*256+mode*2+(outputs==1);
#ifdef PERENCE_HOPPER
            id=sparse80::window_key(id,window);
#endif
            target_plans.run(stream,id,[&]{forward(batch,len,tail,stride,outputs,mode,pack,nullptr,window);});
        } else forward(batch,len,tail,stride,outputs,mode,pack,nullptr,window);
        if((mode&16) && !pack.count) {
            int i=tail?n:0;
            check(cudaMemcpyAsync(hidden+input[i].slot*2048,x+i*2048,2048*4,cudaMemcpyDeviceToDevice,stream));
        }
#ifdef PERENCE_HOPPER
        if(direct) {
            // The last reduction stored directly to mapped host memory.
            // Reuse the row and read the token only after the stream completes.
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            exchange.read(result,outputs);
            return;
        }
#endif
        complete(result,outputs,mode);
    }

    void complete(void *result,int outputs,int mode) {
        check(cudaGetLastError());
        if((mode&3)==3 && !result) return;
        if(outputs) {
            if((mode&3)==1) check(cudaMemcpyAsync(result,tokens,outputs*4,cudaMemcpyDeviceToHost,stream));
            else if((mode&3)==3) check(cudaMemcpyAsync(result,ranked,outputs*sizeof(Ranked),cudaMemcpyDeviceToHost,stream));
            else check(cudaMemcpyAsync(result,logits,size_t(outputs)*vocab*4,cudaMemcpyDeviceToHost,stream));
        }
        check(cudaStreamSynchronize(stream));
    }
};

static thread_local std::string last_error;

template<class F> int guard(F f) {
    try { f(); return 0; }
    catch(const std::exception &e) {last_error=e.what();return -1;}
}

#include "resume.cuh"

extern "C" const char *q4_native_error(){return last_error.c_str();}

extern "C" int q4_native_h20_large_batch([[maybe_unused]] const Engine *e) {
#ifdef PERENCE_HOPPER
    return e->h20.split;
#else
    return 0;
#endif
}

extern "C" int q4_native_keep_busy(Engine *e,int busy) {
    return guard([&]{
        if(!q4_native_h20_large_batch(e) || (busy!=0 && busy!=1))
            throw std::runtime_error("invalid H20 mapping policy");
        e->arena.keep_busy(busy);
        e->index.keep_busy(busy);
        e->states.keep_busy(busy);
        if(e->drafting) e->rings.keep_busy(busy);
    });
}

extern "C" int q4_native_create(Engine **out,int fd,size_t offset,size_t bytes,const Entry *entries,
                           int count,int slots,int pages,int chunk,int graphs,size_t *memory,size_t *reserved,
                           const WeightTransfer *jobs,size_t transfers) {
    return guard([&]{
        auto e=std::make_unique<Engine>();
        e->init(fd,offset,bytes,entries,count,slots,pages,chunk,[&]{
            e->setup(graphs&1,graphs&2,graphs&4);
#ifdef PERENCE_HOPPER
            if(graphs&1) hopper::prepare_projections<Device>(*e);
#endif
            if(graphs&1) e->target_plans.prime(e->stream,[&]{
                e->forward(1,std::min(chunk,64),0,std::min(512,e->capacity/4),1,e->drafting?5:1,{});
            });
        },jobs,transfers);
        size_t free_bytes,total;
        check(cudaMemGetInfo(&free_bytes,&total));
        if(free_bytes+e->initial_mapped<e->arena.reserved()+e->index.reserved()+e->states.reserved()+e->rings.reserved()+e->scratch.reserved()+e->work.reserved()+e->transitions.reserved())
            throw std::runtime_error("insufficient memory for requested context");
        *memory=e->total_bytes;
        reserved[0]=e->arena.reserved();
        reserved[1]=e->index.reserved();
        *out=e.release();
    });
}

extern "C" size_t q4_native_destroy(Engine *e,uint64_t *counts){
    counts[0]=e->target_plans.replays;
    counts[1]=e->draft_plans.replays;
    counts[2]=e->states.high_water();
    counts[3]=e->peak_mapped-e->initial_mapped;
    counts[4]=e->index.high_water();
    size_t peak=e->arena.high_water();
    delete e;
    return peak;
}

extern "C" int q4_native_map(Engine *e,int slot,int start,const int *pages,int count) {
    return guard([&]{
        if(count<1 || start<0 || count>4096-start) throw std::runtime_error("invalid attention map");
        int mapped[4096];
        e->map(slot,pages,mapped,count);
        check(cudaMemcpyAsync(e->pages+slot*4096+start,mapped,count*4,cudaMemcpyHostToDevice,e->stream));
        check(cudaStreamSynchronize(e->stream));
    });
}

extern "C" int q4_native_fork(Engine *e,int src,int dst,int old_page,int new_page) {
    return guard([&]{
        if(src>=0) {
            if(!e->states.active(src)) throw std::runtime_error("missing source state");
            e->acquire(dst);
        } else if(!e->states.active(dst)) return;
        if(e->drafting) e->transitions.fork(e->stream,e->ssm,src,dst);
        state_copy<<<dim3((state_words+conv_words+ple_words)/1024,30),256,0,e->stream>>>(
            e->ssm,e->conv,e->history,src,dst,e->slots);
        float *target=e->hidden+dst*2048;
        if(src<0) check(cudaMemsetAsync(target,0,2048*4,e->stream));
        else check(cudaMemcpyAsync(target,e->hidden+src*2048,2048*4,cudaMemcpyDeviceToDevice,e->stream));
        if(e->drafting){
            auto size=A100Draft::slot_values;
            auto dest=e->draft.ring+dst*size;
            if(src<0) check(cudaMemsetAsync(dest,0,size*sizeof(BF),e->stream));
            else check(cudaMemcpyAsync(dest,e->draft.ring+src*size,size*sizeof(BF),cudaMemcpyDeviceToDevice,e->stream));
        }
        if(new_page>=0) page_copy<<<dim3(128,10),256,0,e->stream>>>(
            e->kv,e->raw_keys,e->keys,old_page,new_page,nullptr,e->layer_span,e->arena.scales());
        check(cudaGetLastError());
        check(cudaStreamSynchronize(e->stream));
        if(src<0) e->release(dst);
    });
}

extern "C" int q4_native_scrub(Engine *e,const int *pages,int count) {
    return guard([&]{
        check(cudaMemcpyAsync(e->freed,pages,count*4,cudaMemcpyHostToDevice,e->stream));
        page_copy<<<dim3(128,10,count),256,0,e->stream>>>(e->kv,e->raw_keys,e->keys,-1,-1,e->freed,e->layer_span,e->arena.scales());
        check(cudaGetLastError());
        check(cudaStreamSynchronize(e->stream));
        e->arena.release(pages,count);
        e->index.release(pages,count);
    });
}

extern "C" int q4_native_rank(Engine *e,const Filter *filters,int count,const unsigned *masks,int words,Ranked *out){
    return guard([&]{
        constexpr int width=vocab/32;
        if(count<1 || count>e->limit || words<0 || words>2*count*width)
            throw std::runtime_error("invalid filter size");
        for(int r=0;r<count;r++)
            for(int offset : {filters[r].offset,filters[r].history})
                if(offset!=-1 && (offset<0 || offset>words-width))
                    throw std::runtime_error("invalid sampling bitmap");
        check(cudaMemcpyAsync(e->filters,filters,count*sizeof(Filter),cudaMemcpyHostToDevice,e->stream));
        if(words) check(cudaMemcpyAsync(e->masks,masks,words*4,cudaMemcpyHostToDevice,e->stream));
        rank_target(e->stream,e->logits,e->filters,e->masks,e->parts,e->ranked,count);
        e->complete(out,count,3);
    });
}

extern "C" int q4_native_step(Engine *e,const Row *rows,const BF *ng,int batch,int len,int tail,int outputs,int mode,void *result,Poll poll,const void *job){
    return guard([&]{e->execute(rows,ng,batch,len,tail,outputs,mode,result,poll,job);});
}

extern "C" int q4_native_shortlist(Engine *e,const int *ids,int count,size_t *bytes) {
    return guard([&]{
        if(!e->drafting) throw std::runtime_error("DFlash2 disabled");
        check(e->draft.set_shortlist(*e,ids,count));
        *bytes=e->total_bytes;
    });
}

extern "C" int q4_native_propose(Engine *e,const Row *anchors,int batch,int steps,int shortlist,
                            const float *temps,const float *uniforms,int *out,int *ids,float *probs) {
    return guard([&]{
        int n=batch*steps;
        if(!e->drafting || batch<1 || batch>e->draft.max_batch || batch>64 || steps<1 || steps>7)
            throw std::runtime_error("invalid draft batch");
        e->work.propose(n);
        e->record_usage();
        // Graphs must never capture a request pointer. Stage only the
        // single, greedy full-vocabulary anchor in engine-owned memory.
        const Row *staged=nullptr;
        int *picks=nullptr;
#ifdef PERENCE_HOPPER
        if(e->exchange.propose(batch,steps,temps!=nullptr,shortlist)) {
            e->exchange.host->row=*anchors;
            staged=&e->exchange.host->row;
            picks=e->exchange.host->tokens;
        }
#endif
        if(!staged) check(cudaMemcpyAsync(e->rows,anchors,batch*sizeof(Row),cudaMemcpyHostToDevice,e->stream));
        if(temps) {
            check(cudaMemcpyAsync(e->temps,temps,batch*4,cudaMemcpyHostToDevice,e->stream));
            check(cudaMemcpyAsync(e->uniforms,uniforms,n*4,cudaMemcpyHostToDevice,e->stream));
        }
        auto propose=[&]{
            if(staged) check(cudaMemcpyAsync(e->rows,staged,sizeof(Row),cudaMemcpyHostToDevice,e->stream));
            check(e->draft.propose(*e,e->rows,batch,steps,temps?e->temps:nullptr,temps?e->uniforms:nullptr,shortlist));
            if(picks) check(cudaMemcpyAsync(picks,e->draft.tokens,n*4,cudaMemcpyDeviceToHost,e->stream));
        };
        if(e->graphs) e->draft_plans.run(e->stream,((batch*8+steps)*2+shortlist)*2+bool(temps),propose);
        else propose();
        if(!picks) check(cudaMemcpyAsync(out,e->draft.tokens,n*4,cudaMemcpyDeviceToHost,e->stream));
        if(temps){
            check(cudaMemcpyAsync(ids,e->draft.ids,n*16*4,cudaMemcpyDeviceToHost,e->stream));
            check(cudaMemcpyAsync(probs,e->draft.probs,n*16*4,cudaMemcpyDeviceToHost,e->stream));
        }
        check(cudaStreamSynchronize(e->stream));
        if(picks) std::memcpy(out,picks,n*sizeof(int));
    });
}

extern "C" int q4_native_commit(Engine *e,const int *take,int batch,int len) {
    return guard([&]{
        if(!e->drafting || batch<1 || batch>64 || batch>e->draft.max_batch || len<2 || len>8)
            throw std::runtime_error("invalid commit batch");
        int positions[512],count=0,m=batch*len;
        for(int i=0;i<batch;i++){
            if(take[i]<1 || take[i]>len) throw std::runtime_error("invalid committed length");
            for(int j=0;j<take[i];j++) positions[count++]=i*len+j;
        }
        auto s=e->stream;
#ifdef PERENCE_HOPPER
        if(e->prefix_commit && batch==1 && len<=4) {
            // With one request, positions are exactly 0..count-1. Reuse
            // the verified rows and taps, and pass count by value.
            e->transitions.commit(len,1,take);
            auto prefix=[&] {
                commit_history<<<dim3(32,31),256,0,s>>>(e->rows,nullptr,len,e->slots,len,
                    e->conv,e->history,e->convolutions,e->lexical,count);
                check(e->draft.ingest(*e,e->rows,e->taps,count));
            };
            if(e->graphs) e->commit_plans.run(s,hopper::commit_key(len,count),prefix);
            else prefix();
            check(cudaStreamSynchronize(s));
            return;
        }
#endif
        check(cudaMemcpyAsync(e->accepted,take,batch*4,cudaMemcpyHostToDevice,s));
        e->transitions.commit(len,batch,take);
        commit_history<<<dim3(32,31,batch),256,0,s>>>(e->rows,e->accepted,len,e->slots,m,
            e->conv,e->history,e->convolutions,e->lexical);
        if(m==count) check(e->draft.ingest(*e,e->rows,e->taps,count));
        else {
            check(cudaMemcpyAsync(e->positions,positions,count*4,cudaMemcpyHostToDevice,s));
            compact_taps<<<dim3(5,count),256,0,s>>>(e->rows,e->positions,e->taps,e->committed,e->bf_input);
            check(e->draft.ingest(*e,e->committed,e->bf_input,count));
        }
        check(cudaStreamSynchronize(s));
    });
}

extern "C" int q4_native_image(Engine *e,const a100_vision::Frame *frames,int count,int h,int w,int offset) {
    return guard([&]{
        if(offset<0 || offset>8192) throw std::runtime_error("invalid image offset");
        if(!frames) {
            e->vision.scrub(*e);
            check(cudaMemsetAsync(e->images,0,offset*2048*sizeof(float),e->stream));
        } else {
            if(count<1 || count>4 || h<2 || w<2 || h>4096/w/count || offset>8192-count*h*w/4)
                throw std::runtime_error("too many image tokens");
            e->work.image(count*h*w,offset);
            e->record_usage();
            e->vision.encode_rgb(*e,frames,count,h,w);
            check(cudaMemcpyAsync(e->images+offset*2048,e->vision.output,count*h*w*2048,cudaMemcpyDeviceToDevice,e->stream));
        }
        check(cudaStreamSynchronize(e->stream));
    });
}
