#pragma once
namespace hc80 {
// Weights can be read before a predecessor has finished. Activations cannot.
__device__ __forceinline__ uint4 fetch16(const BF *p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.b32 {%0,%1,%2,%3},[%4];"
                 :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
    return v;
}
__device__ __forceinline__ float fetch1(const float *p) {
    float v;
    asm volatile("ld.global.ca.f32 %0,[%1];":"=f"(v):"l"(p):"memory");
    return v;
}

__global__ void hc_down(const BF *x,const BF *w,const BF *inject,float *partial) {
    int t=threadIdx.x,warp=t/32,lane=t%32;
    int row=8*blockIdx.x+lane/4,col=blockIdx.y*512+warp*32+(lane%4)*8;
    auto *a=(row<256?w+row*8192:inject+(lane/4%4)*8192)+col;
    constexpr int Prefetch=2;
    uint4 early[Prefetch];
    #pragma unroll
    for(int i=0;i<Prefetch;i++) early[i]=__ldcs(reinterpret_cast<const uint4*>(a+i*128));
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    float4 d{};
    #pragma unroll
    for(int i=0;i<4;i++) {
        auto p=fetch16(x+col+i*128);
        auto b=i<Prefetch?early[i]:__ldcs(reinterpret_cast<const uint4*>(a+i*128));
        mma(d,{p.x,0,p.y,0},b.x,b.y);
        mma(d,{p.z,0,p.w,0},b.z,b.w);
    }
    d=reduce<4>(d,lane,warp);
    if(t<4) reinterpret_cast<float2*>(partial+blockIdx.y*264+8*blockIdx.x)[t]={d.x,d.y};
}

template<int Prefetch>
__global__ void hc_up(const float *normalized,const BF *w,float *out,BF *packed,const float *partial,float *inj,int *ready) {
    int t=threadIdx.x,warp=t/32,lane=t%32,strand=warp/2,part=warp%2;
    // Run the four injection sums separately instead of serializing
    // them with the reduction of the first eight output channels.
    if(blockIdx.x==256) {
        cudaGridDependencySynchronize();
        cudaTriggerProgrammaticLaunchCompletion();
        if(t<4) {
            float z=0;
            #pragma unroll
            for(int i=0;i<16;i++) z+=fetch1(partial+256+t+i*264);
            inj[t]=z;
        }
        return;
    }
    int k=part*32+(lane%4)*8,base=blockIdx.x*8;
    const BF *weights=w+(strand*2048+base+lane/4)*256+k;
    uint4 early[Prefetch];
    #pragma unroll
    for(int i=0;i<Prefetch;i++) early[i]=__ldcs(reinterpret_cast<const uint4*>(weights+i*64));
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    if(ready && !t && !blockIdx.x) *ready=0;
    float activation=0;
    if(!warp) activation=fetch1(normalized+(t/8)*2048+base+t%8);
    __shared__ __align__(16) BF tile[256];
    float v=0;
    #pragma unroll
    for(int i=0;i<16;i++) v+=fetch1(partial+t+i*264);
    tile[t]=gate(v);
    __syncthreads();
    float4 d{};
    #pragma unroll
    for(int i=0;i<4;i++) {
        auto a=vec(tile+k+i*64);
        auto b=i<Prefetch?early[i]:__ldcs(reinterpret_cast<const uint4*>(weights+i*64));
        mma(d,{a.x,0,a.y,0},b.x,b.y);
        mma(d,{a.z,0,a.w,0},b.z,b.w);
    }
    __shared__ float2 buf[8][4];
    if(lane<4) buf[warp][lane]={d.x,d.y};
    __syncthreads();
    // The first warp finishes four strands in parallel, then sums them in order.
    if(!warp) {
        int idx=t%8,j=t/8;
        auto a=buf[2*j][idx/2],b=buf[2*j+1][idx/2];
        float g=idx%2?a.y+b.y:a.x+b.x;
        float f=activation*sigmoid(g);
        float z=f;
        #pragma unroll
        for(int i=1;i<4;i++) z+=__shfl_sync(0xffffffff,f,8*i+idx);
        if(t<8) {
            out[base+t]=z*.25f;
            packed[base+t]=BF(z*.25f);
        }
    }
}

inline void single(cudaStream_t s,const BF *down_w,const BF *up_w,const BF *inject,
                   float *aux,float *buf,float *inj,float *out,BF *scratch,int *ready=nullptr) {
    auto status=hopper::dependent(s,dim3(inject?33:32,16),128,0,hc_down,
                                  scratch,down_w,inject,buf);
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    // The router consumes its own bandwidth during the MLP projection.
    // Leave more capacity for it than for the other single-row consumers.
    auto kernel=ready || !inject?hc_up<2>:hc_up<4>;
    status=hopper::dependent(s,inject?257:256,256,0,kernel,aux,up_w,out,scratch+256,buf,inject?inj:nullptr,ready);
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}

namespace hc80 {
// Load the read-only half-tile before the preceding norm produces activations.
__global__ void verify_down(const BF *x,const BF *w,const BF *inject,float *partial,int m) {
    int lane=threadIdx.x&31,warp=threadIdx.x/32,b=lane/4;
    int row=8*blockIdx.x+b,col=blockIdx.y*512+warp*32+(lane%4)*8;
    auto *a=(row<256?w+row*8192:inject+(b%4)*8192)+col;
    constexpr int Early=2;
    uint4 early[Early];
    #pragma unroll
    for(int i=0;i<Early;i++) early[i]=__ldcs(reinterpret_cast<const uint4*>(a+i*128));
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    float4 d{};
    #pragma unroll
    for(int i=0;i<4;i++) {
        auto p=fetch16(x+min(b,m-1)*8192+col+i*128);
        auto v=i<Early?early[i]:__ldcs(reinterpret_cast<const uint4*>(a+i*128));
        mma(d,{p.x,0,p.y,0},v.x,v.y);
        mma(d,{p.z,0,p.w,0},v.z,v.w);
    }
    d=reduce<4>(d,lane,warp);
    if(!warp && b<m) {
        int offset=(b*16+blockIdx.y)*264+8*blockIdx.x+2*(lane%4);
        *reinterpret_cast<float2*>(partial+offset)={d.x,d.y};
    }
}

__global__ void verify_join(const float *partial,BF *low,float *inj) {
    cudaTriggerProgrammaticLaunchCompletion();
    cudaGridDependencySynchronize();
    finish_row(partial,low,inj);
}

// Half a warp reads 128 contiguous BF16 values of the same channel.
__host__ __device__ constexpr int pair_weight(int t) {
    return t%32/16*8192+t/32*512+t%16*8;
}

// One CTA produces two complete low channels for all four rows. Its 16
// warps handle the original K=512 sections. In an m16n8 MMA, split the
// rows into 4 tokens x 4 stripes and the columns into 2 weights x 4
// stripes. Only matching stripes contribute to each dot product.
// For one live token, read only row zero. The MMA lanes still participate
// in every shuffle and the CTA commits just the first two channels.
template<bool One>
__device__ __forceinline__ void pair_down(const BF *x,const BF *w,const BF *inject,BF *low,float *inj) {
    int t=threadIdx.x,lane=t%32,warp=t/32,group=lane/4;
    int col=blockIdx.x*2,k=warp*512+lane%4*8;
    int row=group/2,stripe=group%2;
    auto weights=col<256?w+col*8192:inject+(col-256)*8192;
    uint4 v[4];
    #pragma unroll
    for(int i=0;i<4;i++)
        v[i]=__ldcs(reinterpret_cast<const uint4*>(weights+pair_weight(t)+i*128));
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    float4 d{};
    #pragma unroll
    for(int i=0;i<4;i++) {
        auto p=x+(One?0:row)*8192+k+stripe*32+i*128;
        auto a=fetch16(p),b=fetch16(p+64);
        mma(d,{a.x,b.x,a.y,b.y},v[i].x,v[i].y);
        mma(d,{a.z,b.z,a.w,b.w},v[i].z,v[i].w);
    }
    // Gather the diagonal without reassociating either FP32 reduction.
    auto take=[](float f,int src){return __shfl_sync(0xffffffff,f,src);};
    // Lanes 0 and 2 of every eight now hold the first term of each
    // channel. Gather the other three terms in K order.
    int base=lane&~5;
    float p=d.x+take(d.y,base+4);
    p+=take(d.z,base+1);
    p+=take(d.w,base+5);
    __shared__ float part[16][8];
    if(!(lane&5)) part[warp][row*2+lane/2%2]=p;
    __syncthreads();
    if(t<(One?2:8)) {
        float sum=0.f;
        #pragma unroll
        for(int i=0;i<16;i++) sum+=part[i][t];
        int c=col+t%2;
        if(c<256) low[t/2*256+c]=gate(sum);
        else inj[t/2*4+c-256]=sum;
    }
}

__global__ __launch_bounds__(512)
void verify_pair4(const BF *x,const BF *w,const BF *inject,BF *low,float *inj) {
    pair_down<false>(x,w,inject,low,inj);
}
__global__ __launch_bounds__(512)
void pair1(const BF *x,const BF *w,const BF *inject,BF *low,float *inj) {
    pair_down<true>(x,w,inject,low,inj);
}

// One warp owns two neighboring channels across all four residual strands.
// Pack the two independent K stripes into opposite quadrants of m16n8.
// A diagonal pair then reproduces the original two FP32 partial sums.
// No cross-warp reduction or intermediate global buffer is required.
constexpr int up_warps=20;
template<bool One>
__device__ __forceinline__ void pair_up(const float *normalized,const BF *low,const BF *w,
                float *out,BF *packed,BF *tap,int *ready) {
    int t=threadIdx.x,warp=t/32,lane=t%32,group=lane/4;
    int strand=group/2,channel=group%2;
    int first=(blockIdx.x*up_warps+warp)*2,col=first+channel;
    int k=(lane%4)*8,row=2*(lane%2);
    // Successors may prefetch weights. This grid and its successors must
    // each wait for the respective producer before accessing live data.
    cudaTriggerProgrammaticLaunchCompletion();
    if(first>=2048) return;  // Warp-uniform tail in the last block.
    // Eight lanes load both K stripes in a single aligned 128-byte line.
    const BF *weights=w+(strand*2048+first)*256+lane%8*8;
    uint4 lo[4],hi[4];
    #pragma unroll
    for(int i=0;i<4;i++) {
        lo[i]=__ldcs(reinterpret_cast<const uint4*>(weights+i*64));
        hi[i]=__ldcs(reinterpret_cast<const uint4*>(weights+i*64+256));
    }
    cudaGridDependencySynchronize();
    if(ready && !t && !blockIdx.x) *ready=0;
    const BF *activ=low+(One?0:group%4)*256+(group/4)*32+k;
    auto *norm=normalized+(One?0:row)*8192+strand*2048+col;
    float gx=fetch1(norm),gy=One?0.f:fetch1(norm+8192);
    float4 d{};
    #pragma unroll
    for(int i=0;i<4;i++) {
        auto a=fetch16(activ+i*64);
        mma(d,{lo[i].x,hi[i].x,lo[i].y,hi[i].y},a.x,a.y);
        mma(d,{lo[i].z,hi[i].z,lo[i].w,hi[i].w},a.z,a.w);
    }
    auto take=[](float v,int src){return __shfl_sync(0xffffffff,v,src);};
    // In each octet, lanes 0/1 own the first channel and 6/7 the second.
    // Exchange their diagonal terms with all lanes active. For both
    // channels add the low stripe first, then round the gated product.
    float ax=d.x+take(d.x,lane^6),ay=d.y+take(d.y,lane^6);
    float bx=take(d.z,lane^6)+d.z,by=take(d.w,lane^6)+d.w;
    float x=__fmul_rn(gx,sigmoid(channel?bx:ax));
    float y=__fmul_rn(gy,sigmoid(channel?by:ay));
    float a=x,b=y;
    int home=6*channel+lane%2;
    #pragma unroll
    for(int i=1;i<4;i++) {
        a+=take(x,home+8*i);
        b+=take(y,home+8*i);
    }
    a*=.25f;b*=.25f;
    float c=take(a,lane|6),e=take(b,lane|6);
    if(lane>=(One?1:2)) return;
    auto send=[&](int r,float f,float g) {
        int i=r*2048+first;
        *reinterpret_cast<float2*>(out+i)={f,g};
        auto bits=pair(f,g);
        *reinterpret_cast<unsigned*>(packed+i)=bits;
        if(tap) *reinterpret_cast<unsigned*>(tap+r*10240+first)=bits;
    };
    send(row,a,c);
    if constexpr(!One) send(row+1,b,e);
}

__global__ __launch_bounds__(up_warps*32)
void verify_up4(const float *normalized,const BF *low,const BF *w,
                float *out,BF *packed,BF *tap,int *ready) {
    pair_up<false>(normalized,low,w,out,packed,tap,ready);
}
__global__ __launch_bounds__(up_warps*32)
void pair_up1(const float *normalized,const BF *low,const BF *w,
                float *out,BF *packed,BF *tap,int *ready) {
    pair_up<true>(normalized,low,w,out,packed,tap,ready);
}

inline void one_link(cudaStream_t s,const BF *down_w,const BF *up_w,const BF *inject,
                     float *aux,float *buf,float *inj,float *out,BF *scratch,int *ready,BF *tap=nullptr) {
    auto *low=reinterpret_cast<BF*>(buf);
    auto st=hopper::dependent(s,130,512,0,pair1,scratch,down_w,inject,low,inj);
    if(st!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(st));
    st=hopper::dependent(s,(1024+up_warps-1)/up_warps,up_warps*32,0,
                         pair_up1,aux,low,up_w,out,scratch+256,tap,ready);
    if(st!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(st));
}

inline void verify_links(cudaStream_t s,const BF *down_w,const BF *up_w,const BF *inject,
                         float *aux,float *buf,float *inj,float *out,int m,BF *scratch,BF *tap,int *ready=nullptr) {
    // The paired kernel reads the full packed input until the last CTA.
    // Store its 1024 BF16 results in the dead projection scratch instead.
    if(m==1 && inject) return one_link(s,down_w,up_w,inject,aux,buf,inj,out,scratch,ready,tap);
    if(m==4 && inject) {
        auto *low=reinterpret_cast<BF*>(buf);
        auto st=hopper::dependent(s,130,512,0,verify_pair4,scratch,down_w,inject,low,inj);
        if(st!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(st));
        st=hopper::dependent(s,(1024+up_warps-1)/up_warps,up_warps*32,0,
                             verify_up4,aux,low,up_w,out,scratch+1024,tap,ready);
        if(st!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(st));
        return;
    }
    auto grid=dim3(inject?33:32,16);
    auto st=hopper::dependent(s,grid,128,0,verify_down,scratch,down_w,inject,buf,m);
    if(st!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(st));
    st=hopper::dependent(s,dim3(inject?5:4,m),64,0,verify_join,buf,scratch,inject?inj:nullptr);
    if(st!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(st));
    st=hopper::dependent(s,256,256,0,up<false,false,true,true>,aux,scratch,up_w,out,m,
                         scratch+256*m,static_cast<const float*>(nullptr),static_cast<float*>(nullptr),tap,ready);
    if(st!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(st));
}
}
