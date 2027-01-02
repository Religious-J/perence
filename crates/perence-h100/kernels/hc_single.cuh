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
