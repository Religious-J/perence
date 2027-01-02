#pragma once

namespace hopper {

// The preceding grid writes x. Keep its loads coherent and after the
// dependency wait even under nvcc's read-only cache optimization.
__device__ __forceinline__ uint4 read_activation(const BF *p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.b32 {%0,%1,%2,%3},[%4];"
                 :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
    return v;
}

// The hyper-connection already wrote a packed BF16 row. Each CTA computes
// eight columns from that row. Keep the exact K partition and FP32 sum order
// of hc80::project: 8 partials for the main weights, 16 for the side weights.
template<int Main>
__global__ __launch_bounds__(256,4)
void decode_qkv(const BF *x,const BF *__restrict__ main_w,
                const BF *__restrict__ side_w,float *__restrict__ out,
                float *__restrict__ aux) {
    constexpr int K=2048;
    int t=threadIdx.x,warp=t/32,lane=t%32,k=warp*32+(lane%4)*8;
    // Schedule the smaller, longer side reduction first. The main weights
    // have eight 16-byte loads per thread, all independent of the input.
    int col=blockIdx.x*8+Main;
    if(col>=gridDim.x*8) col-=gridDim.x*8;
    auto *a=x+k;
    if(col>=Main) {
        col-=Main;
        auto *b=side_w+(col+lane/4)*K+k;
        uint4 side[8];
        #pragma unroll
        for(int j=0;j<8;j++) side[j]=__ldcs(reinterpret_cast<const uint4*>(b+j*256));
        cudaGridDependencySynchronize();
        __shared__ float2 part[16][4];
        #pragma unroll
        for(int i=0;i<2;i++) {
            float4 d{};
            #pragma unroll
            for(int j=0;j<K;j+=512) {
                auto act=read_activation(a+i*256+j);
                auto w=side[i+j/256];
                hc80::mma(d,{act.x,0,act.y,0},w.x,w.y);
                hc80::mma(d,{act.z,0,act.w,0},w.z,w.w);
            }
            if(lane<4) part[warp+i*8][lane]={d.x,d.y};
        }
        __syncthreads();
        if(t<4) {
            auto v=part[0][t];
            #pragma unroll 2
            for(int j=1;j<16;j++) {
                v.x+=part[j][t].x;
                v.y+=part[j][t].y;
            }
            reinterpret_cast<float2*>(aux+col)[t]={float(BF(v.x)),float(BF(v.y))};
        }
        return;
    }

    // Stream the weights. They are consumed once per token.
    auto *b=main_w+(col+lane/4)*K+k;
    // Only the weights are independent of the preceding hyper-connection.
    constexpr int Early=8;
    uint4 first[Early];
    #pragma unroll
    for(int i=0;i<Early;i++) first[i]=__ldcs(reinterpret_cast<const uint4*>(b+i*256));
    cudaGridDependencySynchronize();
    float4 d{};
    #pragma unroll
    for(int i=0;i<K/256;i++) {
        auto act=read_activation(a+i*256);
        auto w=first[i];
        hc80::mma(d,{act.x,0,act.y,0},w.x,w.y);
        hc80::mma(d,{act.z,0,act.w,0},w.z,w.w);
    }
    // Only the first four lanes contain this token's eight outputs.
    __shared__ float2 partial[8][4];
    if(lane<4) partial[warp][lane]={d.x,d.y};
    __syncthreads();
    if(t>=4) return;
    #pragma unroll
    for(int i=1;i<8;i++) {
        d.x+=partial[i][t].x;
        d.y+=partial[i][t].y;
    }
    reinterpret_cast<float2*>(out+col)[t]={float(BF(d.x)),float(BF(d.y))};
}

// Single-request DFlash2 verification, 2..4 rows from the HC's packed output.
// Keep hc80::project's K partition, FP32 reduction order and BF16 boundary.
// Side CTAs run first and compute 16 partials with the same 8 warps as main.
__global__ __launch_bounds__(256,4)
void verify_qkv(const BF *__restrict__ x,const BF *__restrict__ main_w,
                const BF *__restrict__ side_w,float *__restrict__ out,
                float *__restrict__ aux,int m,int n,int width) {
    constexpr int K=2048;
    int t=threadIdx.x,warp=t/32,lane=t%32,row=lane/4,k=warp*32+(lane%4)*8;
    int col=blockIdx.x*8;
    auto *a=x+min(row,m-1)*K+k;
    if(col<width) {
        auto *b=side_w+(col+row)*K+k;
        __shared__ float2 partial[16][16];
        #pragma unroll
        for(int i=0;i<2;i++) {
            auto d=hc80::dot<K,16>(a+i*256,b+i*256);
            if(row<m) partial[warp+i*8][lane]={d.x,d.y};
        }
        __syncthreads();
        if(t<4*m) {
            auto v=partial[0][t];
            #pragma unroll 2
            for(int j=1;j<16;j++) {
                v.x+=partial[j][t].x;
                v.y+=partial[j][t].y;
            }
            reinterpret_cast<float2*>(aux+row*width+col)[lane%4]={float(BF(v.x)),float(BF(v.y))};
        }
        return;
    }
    col-=width;
    auto *b=main_w+(col+row)*K+k;
    auto d=hc80::reduce<8>(hc80::dot<K,8>(a,b),lane,warp);
    if(!warp && row<m)
        reinterpret_cast<float2*>(out+row*n+col)[lane%4]={float(BF(d.x)),float(BF(d.y))};
}

// Only the projection's current token is pending. Its slot, filter and
// three history entries are independent of the live QKV and can be read early.
__global__ void decode_conv(const Row *rows,const float *raw,const BF *filter,
                            float *history,float *qkv) {
    int ch=blockIdx.x*256+threadIdx.x;
    float4 w=unpack4(filter+ch*4);
    auto *p=history+size_t(rows[0].slot)*24576+ch;
    float a=p[0],b=p[8192],c=p[16384];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    cudaTriggerProgrammaticLaunchCompletion();
    float v=hc80::fetch1(raw+ch);
    qkv[ch]=swish(fmaf(a,w.x,fmaf(b,w.y,fmaf(c,w.z,v*w.w))));
    p[0]=b;p[8192]=c;p[16384]=v;
}

__device__ __forceinline__ float4 current4(const float *p) {
    float4 f;
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3},[%4];"
                 :"=f"(f.x),"=f"(f.y),"=f"(f.z),"=f"(f.w):"l"(p):"memory");
    return f;
}

// Like step<...,true,...>, one warp per group of output channels. Keep
// the full warp reduction and the state rounding sequence of the baseline.
template<int Layers,int V>
__global__ void decode_state(const Row *rows,const float *qkv,const float *ab,const BF *decay,
                             const BF *bias,float *state,float *out) {
    int head=blockIdx.y,lane=threadIdx.x%32;
    int value=(blockIdx.x*4+threadIdx.x/32)*V;
    float *p=state+((size_t(rows[0].slot)*Layers*32+head)*128+value)*128+lane*4;
    float4 h[V];
    #pragma unroll
    for(int j=0;j<V;j++) h[j]=__ldcs(reinterpret_cast<const float4*>(p+128*j));
    // decode_conv signals only after the projection has finished writing ab.
    float a=-__expf(float(decay[head])),z=hc80::fetch1(ab+head)+float(bias[head]);
    float g=__expf(a*(fmaxf(z,0.f)+log1pf(__expf(-fabsf(z)))));
    float beta=logistic(hc80::fetch1(ab+32+head));
    asm volatile("griddepcontrol.wait;" ::: "memory");
    cudaTriggerProgrammaticLaunchCompletion();
    auto *src=qkv+(head/2)*128+lane*4;
    float4 q=current4(src),k=current4(src+2048);
    float2 values[V/2];
    #pragma unroll
    for(int j=0;j<V;j+=2) {
        auto &v=values[j/2];
        asm volatile("ld.global.ca.v2.f32 {%0,%1},[%2];"
            :"=f"(v.x),"=f"(v.y):"l"(qkv+4096+head*128+value+j):"memory");
    }
    q=scaled(q,rsqrtf(warp_sum(dot4(q,q))+1e-6f)*0.08838834764831845f);
    k=scaled(k,rsqrtf(warp_sum(dot4(k,k))+1e-6f));
    #pragma unroll
    for(int v=0;v<V;v+=2) {
        float2 val=values[v/2];
        float p0=warp_sum(dot4(h[v],k)),p1=warp_sum(dot4(h[v+1],k));
        h[v]=accum(scaled(h[v],g),k,(val.x-g*p0)*beta);
        h[v+1]=accum(scaled(h[v+1],g),k,(val.y-g*p1)*beta);
        float2 result={warp_sum(dot4(h[v],q)),warp_sum(dot4(h[v+1],q))};
        if(!lane) *reinterpret_cast<float2*>(out+head*128+value+v)=result;
    }
    #pragma unroll
    for(int v=0;v<V;v++) __stcs(reinterpret_cast<float4*>(p+128*v),h[v]);
}

template<int Layers,int V=4>
inline cudaError_t decode_gdn(cudaStream_t s,const Row *rows,const float *raw,const BF *filter,
                              float *history,float *qkv,const float *ab,const BF *decay,const BF *bias,
                              float *state,float *out) {
    auto status=dependent(s,32,256,0,decode_conv,rows,raw,filter,history,qkv);
    if(status!=cudaSuccess) return status;
    return dependent(s,dim3(32/V,32),128,0,decode_state<Layers,V>,rows,qkv,ab,decay,bias,state,out);
}

// Same delta_values as the normal GDN path. Write the GEMM input directly.
__global__ void delta_pack(const float *raw,const float *x,const BF *norm,BF *packed) {
    int t=blockIdx.x*128+threadIdx.x;
    auto f=delta_values(raw,x,norm,0,4*t);
    reinterpret_cast<uint2*>(packed)[t]={hc80::pair(f.x,f.y),hc80::pair(f.z,f.w)};
}

// Verify uses the same delta normalization as delta_norm, packing each row
// directly for the BF16 GEMM instead of materializing an FP32 activation.
template<class Raw>
__global__ void delta_pack_rows(const float *raw,const Raw *x,const BF *norm,BF *packed) {
    int row=blockIdx.y,t=blockIdx.x*128+threadIdx.x;
    auto f=delta_values(raw,x,norm,row,4*t);
    reinterpret_cast<uint2*>(packed)[row*1024+t]={hc80::pair(f.x,f.y),hc80::pair(f.z,f.w)};
}

// The linked GDN grid signals only once QKV (including z) is complete.
// Compute its independent sigmoid term before waiting for the recurrent output.
__global__ void overlap_delta(const float *raw,const float *x,const BF *norm,BF *packed) {
    // Only the output projection's read-only weights are independent.
    cudaTriggerProgrammaticLaunchCompletion();
    int row=blockIdx.y,t=blockIdx.x*128+threadIdx.x,offset=t*4;
    auto z=load4(x+row*12288+8192+offset),w=unpack4(norm+offset%128);
    z={logistic(z.x),logistic(z.y),logistic(z.z),logistic(z.w)};
    asm volatile("griddepcontrol.wait;" ::: "memory");
    auto f=load4(raw+row*4096+offset);
    f=scaled(f,rsqrtf(warp_sum(dot4(f,f))/128.f+1e-6f));
    reinterpret_cast<uint2*>(packed)[row*1024+t]={
        hc80::pair(f.x*w.x*z.x,f.y*w.y*z.y),hc80::pair(f.z*w.z*z.z,f.w*w.w*z.w)};
}
inline cudaError_t linked_pack(cudaStream_t s,const float *raw,const float *x,const BF *norm,BF *packed,int rows=4) {
    return dependent(s,dim3(8,rows),128,0,overlap_delta,raw,x,norm,packed);
}

// The hyper-connection produces x and uses the output buffer as scratch.
// Neither is safe before the wait. The weights are independent.
__global__ __launch_bounds__(256,4) void verify_pipeline_qkv(const BF *x,const BF *__restrict__ main_w,
                 const BF *__restrict__ side_w,float *out,float *aux,int m,int n,int width) {
    constexpr int K=2048;
    cudaTriggerProgrammaticLaunchCompletion();
    int t=threadIdx.x,warp=t/32,lane=t%32,row=lane/4,k=warp*32+(lane%4)*8;
    int col=blockIdx.x*8;
    auto *a=x+min(row,m-1)*K+k;
    if(col<width) {
        auto *b=side_w+(col+row)*K+k;
        uint4 early[8];
        #pragma unroll
        for(int i=0;i<8;i++)early[i]=__ldcs(reinterpret_cast<const uint4*>(b+i*256));
        cudaGridDependencySynchronize();
        __shared__ float2 partial[16][16];
        #pragma unroll
        for(int i=0;i<2;i++) {
            float4 d{};
            #pragma unroll
            for(int j=0;j<8;j+=2) {
                auto act=read_activation(a+(i+j)*256);
                auto w=early[i+j];
                hc80::mma(d,{act.x,0,act.y,0},w.x,w.y);
                hc80::mma(d,{act.z,0,act.w,0},w.z,w.w);
            }
            if(row<m)partial[warp+i*8][lane]={d.x,d.y};
        }
        __syncthreads();
        if(t<4*m) {
            auto v=partial[0][t];
            #pragma unroll 2
            for(int j=1;j<16;j++) {
                v.x+=partial[j][t].x;
                v.y+=partial[j][t].y;
            }
            reinterpret_cast<float2*>(aux+row*width+col)[lane%4]={float(BF(v.x)),float(BF(v.y))};
        }
        return;
    }
    col-=width;
    auto *b=main_w+(col+row)*K+k;
    uint4 first[8];
    #pragma unroll
    for(int i=0;i<8;i++) first[i]=__ldcs(reinterpret_cast<const uint4*>(b+i*256));
    cudaGridDependencySynchronize();
    float4 d{};
    #pragma unroll
    for(int i=0;i<8;i++) {
        auto act=read_activation(a+i*256);
        auto w=first[i];
        hc80::mma(d,{act.x,0,act.y,0},w.x,w.y);
        hc80::mma(d,{act.z,0,act.w,0},w.z,w.w);
    }
    __shared__ float2 partial[8][16];
    if(row<m)partial[warp][lane]={d.x,d.y};
    __syncthreads();
    if(t>=4*m)return;
    #pragma unroll
    for(int i=1;i<8;i++) {
        d.x+=partial[i][t].x;
        d.y+=partial[i][t].y;
    }
    reinterpret_cast<float2*>(out+row*n+col)[lane%4]={float(BF(d.x)),float(BF(d.y))};
}

// Every eight neighboring lanes read a complete 128-byte line. One
// eight-lane group covers two adjacent K stripes of the same BF16 row.
// QKV pairs neighboring output channels. For the large LM head, read
// the first four channels together, then the other four.
template<bool Head>
__host__ __device__ constexpr int four_weight(int t,int half) {
    int group=t%32/8,col=Head?group+4*half:group*2+half;
    return col*2048+t/32*64+t%8*8;
}

template<int Early,bool Head,int Rows=4>
__device__ __forceinline__
void four_product(const BF *x,const BF *main_w,const BF *side_w,
                  float *out,float *aux,int n,int width) {
    if constexpr(!Head) cudaTriggerProgrammaticLaunchCompletion();
    int t=threadIdx.x,warp=t/32,lane=t%32,col=blockIdx.x*8;
    bool side=!Head && col<width;
    if(!side) col-=width;
    auto *w=(side?side_w:main_w)+col*2048;
    static_assert(Rows>=1 && Rows<=4);
    // Replicate a live row into the unused MMA columns. Never read past
    // the compact HC input or write the padding columns to user scratch.
    auto *b=x+min(lane/4%4,Rows-1)*2048+warp*64+lane%4*8+lane/16*32;
    uint4 lo[8],hi[8];
    // Stream weights once. Leave L1 available to the four HC input rows.
    auto weight=[](const BF *p) {
        uint4 v;
        asm volatile("ld.global.L1::no_allocate.L2::128B.v4.b32 {%0,%1,%2,%3},[%4];"
                     :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
        return v;
    };
    // The second stream has the same lane mapping. Keep one base address
    // live and encode the channel distance as a constant displacement.
    auto *line=w+four_weight<Head>(t,0);
    constexpr int distance=four_weight<Head>(0,1)-four_weight<Head>(0,0);
    auto load=[&](int i) {
        lo[i]=weight(line+i*256);
        hi[i]=weight(line+distance+i*256);
    };
    #pragma unroll
    for(int i=0;i<Early;i++) load(i);
    if constexpr(!Head) cudaGridDependencySynchronize();
    float4 d[2]{};
    auto dot=[&](int j,int p) {
        auto v=read_activation(b+j*256);
        if(j>=Early) load(j);
        auto l=lo[j],h=hi[j];
        hc80::mma(d[p],{l.x,h.x,l.y,h.y},v.x,v.y);
        hc80::mma(d[p],{l.z,h.z,l.w,h.w},v.z,v.w);
    };
    if(side) {
        #pragma unroll
        for(int j=0;j<8;j++) dot(j,j%2);
    } else {
        #pragma unroll
        for(int j=0;j<8;j++) dot(j,0);
    }

    // The two halves of the MMA now correspond to two channels. Only
    // publish entries where the activation and weight stripes match.
    __shared__ float partial[Head?8:16][32];
    int stripe=lane/4%2,group=lane/8;
    auto put=[&](int j) {
        int p=2*warp+stripe+8*j;
        int idx=(Head?group:group*2)*4+2*(lane%2);
        constexpr int delta=Head?16:4;
        partial[p][idx]=d[j].x;
        partial[p][idx+1]=d[j].y;
        partial[p][idx+delta]=d[j].z;
        partial[p][idx+delta+1]=d[j].w;
    };
    if(stripe==lane%4/2) {
        put(0);
        if(side) put(1);
    }
    __syncthreads();
    if(t>=32 || t%4>=Rows) return;
    float v=partial[0][t];
    #pragma unroll
    for(int i=1;i<8;i++) v+=partial[i][t];
    if(side) {
        #pragma unroll 2
        for(int i=8;i<16;i++) v+=partial[i][t];
    }
    int stride=side?width:n;
    (side?aux:out)[col+(t%4)*stride+t/4]=Head?v:float(BF(v));
}

template<int Early>
__global__ __launch_bounds__(128)
void verify_four_qkv(const BF *x,const BF *main_w,const BF *side_w,
                     float *out,float *aux,int n,int width) {
    four_product<Early,false>(x,main_w,side_w,out,aux,n,width);
}

// Final HC has already finished. Stream all eight fragments and leave
// rounding, ties and non-finite handling to the existing greedy selector.
// A 40-register budget keeps at least 12 independent blocks in flight
// per SM on Hopper while the full-vocabulary reads miss in L2.
__global__ __launch_bounds__(128,12)
void verify_head4(const BF *x,const BF *w,float *logits,int vocab) {
    four_product<8,true>(x,w,nullptr,logits,nullptr,vocab,0);
}

template<int Rows,int Early>
__global__ __launch_bounds__(128)
void short_qkv(const BF *x,const BF *main_w,const BF *side_w,
               float *out,float *aux,int n,int width) {
    four_product<Early,false,Rows>(x,main_w,side_w,out,aux,n,width);
}

inline auto short_projection(int rows,int width) {
    if(rows==1) return width==64?short_qkv<1,3>:short_qkv<1,4>;
    if(rows==2) return width==64?short_qkv<2,3>:short_qkv<2,4>;
    return width==64?short_qkv<3,3>:short_qkv<3,4>;
}

template<int Rows>
__global__ __launch_bounds__(128,12)
void short_head(const BF *x,const BF *w,float *logits,int vocab) {
    four_product<8,true,Rows>(x,w,nullptr,logits,nullptr,vocab,0);
}

inline cudaError_t project_short_head(cudaStream_t s,const BF *x,const BF *w,float *logits,
                                      int rows,int vocab) {
    if((rows!=1 && rows!=3) || vocab%8) return cudaErrorInvalidValue;
    auto kernel=rows==1?short_head<1>:short_head<3>;
    kernel<<<vocab/8,128,0,s>>>(x,w,logits,vocab);
    return cudaGetLastError();
}

inline cudaError_t verify_pipeline(cudaStream_t s,const BF *x,const BF *w,const BF *side,float *out,
                                   float *aux,int m,int n,int width) {
    // Limit the shorter grid to the H20 verifier's known GDN and QSA shapes.
    if(m>=1 && m<4 && ((n==12288 && width==64) || (n==9216 && (width==128 || width==640))))
        return dependent(s,(n+width)/8,128,0,short_projection(m,width),x,w,side,out,aux,n,width);
    if(m==4 && n==12288 && width==64)
        return dependent(s,(n+width)/8,128,0,verify_four_qkv<3>,x,w,side,out,aux,n,width);
    if(m==4 && n==9216 && (width==128 || width==640))
        return dependent(s,(n+width)/8,128,0,verify_four_qkv<4>,x,w,side,out,aux,n,width);
    return dependent(s,(n+width)/8,256,0,verify_pipeline_qkv,x,w,side,out,aux,m,n,width);
}
}
