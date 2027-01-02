#pragma once
#include "fp8.cuh"
#include <cuda_bf16.h>
#include "panel.cuh"
#include "../../perence-a100/kernels/bf_dot.cuh"
#include <type_traits>
#include "../../perence-a100/kernels/expert_plan.cuh"

namespace hopper::experts {

constexpr int hidden=2048;
constexpr int width=512;
constexpr int routes=8;
constexpr int total=routes+1;

inline int tile_height(int m,bool block=false,bool h20=false) {
    // At 32-48 concurrent four-row packs the block kernel favors
    // narrow tiles. The row kernel can retain TMA Down through m=256.
    if(h20 && block && m<=192) return 8;
    if(h20 && !block && m>192 && m<=256) return 16;
    if(m<=192) return m<=112?8:16;
    // Prefill with 128-column scales accumulates after every K panel.
    // A 32-row tile bounds register and shared-memory demand on SM90.
    if(block) return 32;
    if(m<1536) return m<992?32:48;
    return m<7680?64:96;
}

inline bool packed_batch(int m,bool h20) {
    return h20 && tile_height(m,true,true)==32;
}

// Short row FP8 prefills on H20 leave many partially filled 48/64-row
// tiles. Reuse the block path's 32-row capacity, with row scales throughout.
inline bool compact_prompt(int m) {return m>=992 && m<=4096;}

inline int tile_capacity(int m,int rows) {
    return m*routes<=256?m*routes:256+(m*routes-256)/rows;
}

inline int capacity(int m,bool block=false,bool h20=false) {
    return tile_capacity(m,tile_height(m,block,h20));
}

inline size_t bytes(int m) {
    if(m<1 || m>8192) return 0;
    constexpr size_t per_token=total*(hidden*sizeof(float)+width+4*sizeof(float))+routes*sizeof(int);
    // Bound all layouts, including row FP8's smaller tiles at 193..256.
    const int block=capacity(m,true,true),row=capacity(m,false,true);
    return size_t(m)*per_token+(1+(block>row?block:row))*sizeof(int4);
}

struct Panel {
    const int8_t *gu;
    const float *gs;
    const int8_t *down;
    const float *ds;
};

// Decode only. A null mid keeps the original grids. A null gu with
// a live mid means the router grid already produced shared SwiGLU.
struct SharedCta {
    const float *x=nullptr;
    const BF *gu=nullptr;
    const BF *down=nullptr;
    BF *mid=nullptr;
};

struct Routes {
    const int *ids;
    bool prepared=false;
    // Non-null selects routed block quantization. When prepared, route_plan also packed this input.
    const float *block_input=nullptr;
    // The last m rows of terms are reserved for BF16 shared Down.
    bool bf16_shared=false;
    SharedCta extra{};
    cudaEvent_t join=nullptr;
    // Optional non-aliasing storage for the 8 x 512 BF16-rounded values.
    float *warp_mid=nullptr;
    bool verify4_grouped=false;
    bool h20_verify4=false;
    bool h20_row=false;
    bool h20_prefill=false;
    bool h20_batch=false;
    // Quantized activations and raw Top-8 IDs are ready, sorting is pending.
    bool input_ready=false;
};

struct Workspace {
    int4 *tiles;
    int *sorted; // Direct expert IDs in Top-8 order for prepared warp decode, sorted ranks otherwise.
    float *terms;
    int8_t *hq;
    float *hs;
    int m;
    bool bf16_shared=false;
    SharedCta extra{};
};

inline Workspace layout(void *base,int m,bool block=false,bool h20=false) {
    auto tiles=static_cast<int4*>(base);
    auto sorted=reinterpret_cast<int*>(tiles+capacity(m,block,h20)+1);
    auto terms=reinterpret_cast<float*>(sorted+m*routes);
    auto hq=reinterpret_cast<int8_t*>(terms+m*total*hidden);
    auto hs=reinterpret_cast<float*>(hq+m*total*width);
    return {tiles,sorted,terms,hq,hs,m};
}

__device__ __forceinline__ float sigmoid(float x) {
    return __frcp_rn(1.f+expf(-x));
}

__device__ __forceinline__ float rounded(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float swiglu_value(float g,float u) {
    return __fdiv_rn(g,1.f+expf(-g))*u;
}

__device__ __forceinline__ float gated_product(float g,float u,bool bf16) {
    return bf16?rounded(swiglu_value(rounded(g),rounded(u))):swiglu_value(g,u);
}

struct Reduction {
    const float4 *terms;
    const float *scores;
    const float *gate;
    bool bf16_shared=false;
    bool packed_down=false;

    template<bool Packed=false>
    __device__ __forceinline__ float4 sum_at(int token,int row,int m) const {
        float4 sum={};
        #pragma unroll
        for(int r=0;r<total;r++) {
            int i=r==routes?m*routes+token:token*routes+r;
            const int off=i*(hidden/4)+row;
            const float4 v=Packed?unpack4(reinterpret_cast<const BF*>(terms)+off*4):terms[off];
            float s=r==routes?sigmoid(gate[token]):scores[i];
            if(r==routes && bf16_shared) {
                // Round each branch at its BF16 output, then combine.
                s=rounded(sigmoid(rounded(gate[token])));
                return {rounded(rounded(sum.x)+rounded(s*rounded(v.x))),
                        rounded(rounded(sum.y)+rounded(s*rounded(v.y))),
                        rounded(rounded(sum.z)+rounded(s*rounded(v.z))),
                        rounded(rounded(sum.w)+rounded(s*rounded(v.w)))};
            }
            sum.x=fmaf(s,v.x,sum.x);
            sum.y=fmaf(s,v.y,sum.y);
            sum.z=fmaf(s,v.z,sum.z);
            sum.w=fmaf(s,v.w,sum.w);
        }
        return sum;
    }
};

__global__ void reduce(Reduction pending,float4 *y,int m) {
    int t=blockIdx.x*256+threadIdx.x;
    y[t]=pending.packed_down?pending.sum_at<true>(t/(hidden/4),t%(hidden/4),m)
                            :pending.sum_at(t/(hidden/4),t%(hidden/4),m);
}

// The four-stage Gate pipeline is for short block-scaled tiles only.
constexpr int gate_depth=4;
constexpr int down_depth=2;
constexpr int prefill_depth=2;

// The weight panels stream through L2. Prefer keeping activations and scales.
__device__ __forceinline__ void stream_weight(unsigned dst,const int8_t *src) {
    unsigned long long hint;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(hint));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2;" ::
                 "r"(dst),"l"(src),"l"(hint):"memory");
}
template<bool Gate,int Rows,bool Block>
__device__ __forceinline__ void stage(unsigned dst,const int8_t *matrix,
                                      const int8_t *const (&src)[(Rows+15)/16],int p,int limit) {
    constexpr int K=Gate?hidden:width;
    const int row=(threadIdx.x%128)/8,seg=threadIdx.x%8;
    const int offset=p+seg*16;
    #pragma unroll
    for(int i=0;i<64;i+=16) {
        int channel=Gate?i/2+row%8+(row/8)*width:i+row;
        if constexpr(Block && (Rows==8 || Rows==32))
            stream_weight(dst+swizzle(i+row,seg),matrix+channel*K+offset);
        else
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                :: "r"(dst+swizzle(i+row,seg)),"l"(matrix+channel*K+offset) : "memory");
    }
    #pragma unroll
    for(int i=0;i<Rows;i+=16) {
        // Zero-fill inactive rows instead of duplicating the last live input.
        if constexpr(Block && Rows==8) {
            if(row<8) copy16(dst+8192+swizzle(row,seg),src[0]+offset,row<limit);
        } else if constexpr(Block && Rows==32 && Gate) {
            copy16(dst+8192+swizzle(i+row,seg),src[i/16]+offset,i+row<limit);
        } else if(Rows>=16 || row<Rows)
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                :: "r"(dst+8192+swizzle(i+row,seg)),"l"(src[i/16]+offset) : "memory");
    }
}

// Gate writes only the first m*9*512 floats of terms; down reuses the rest after quant_mid128.
__host__ __device__ inline int8_t *routed_input(Workspace ws) {
    return reinterpret_cast<int8_t*>(ws.terms+ws.m*total*width);
}
__host__ __device__ inline float *routed_scales(Workspace ws) {
    return reinterpret_cast<float*>(routed_input(ws)+ws.m*hidden);
}
static_assert(total*(hidden-width)*sizeof(float)>=hidden+hidden/128*sizeof(float));
// When the shared Down runs concurrently, its BF16 region must start
// beyond both the routed Gate scratch and the FP8 input with its scales.
static_assert(total*width*sizeof(float)+hidden+hidden/128*sizeof(float)<=routes*hidden*sizeof(BF));

__device__ __forceinline__ float group_scale128(float4 v) {
    float peak=__uint_as_float(__reduce_max_sync(0xffffffff,__float_as_uint(peak4(v))));
    return peak_scale(peak);
}

// In the mixed path the reference quantizer computes both multipliers
// directly from amax. Inverting a rounded scale changes some E4M3 ties.
template<bool Rounded=false>
__device__ __forceinline__ void pack_group(float4 v,int *q,float *scales,int i,bool mixed) {
    float s,inv;
    if(mixed) {
        if constexpr(!Rounded) v={rounded(v.x),rounded(v.y),rounded(v.z),rounded(v.w)};
        float peak=__uint_as_float(__reduce_max_sync(0xffffffff,__float_as_uint(peak4(v))));
        peak=fmaxf(peak,1e-10f);
        s=peak*(1.f/448.f);
        inv=__fdividef(448.f,peak); // match the fast division in SGLang group quant
    } else {
        s=group_scale128(v);
        inv=__frcp_rn(s);
    }
    if(!(threadIdx.x&31)) scales[i/32]=s;
    q[i]=pack4(v,inv);
}

__global__ void quant_input128(const float4 *__restrict__ x,int *__restrict__ q,
                               float *__restrict__ scales,bool mixed=false) {
    int i=(blockIdx.y*4+blockIdx.x)*128+threadIdx.x;
    pack_group(x[i],q,scales,i,mixed);
}

// Signal the next grid before consuming Gate. Do not mark the PDL-produced
// input (or grouped xs below) restrict. A read-only load can move before wait.
template<bool Linked,bool RoutedOnly=false>
__global__ void quant_mid128(const float4 *x,int *__restrict__ q,float *__restrict__ scales) {
    if constexpr(Linked) {
        cudaTriggerProgrammaticLaunchCompletion();
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    int i=blockIdx.x*128+threadIdx.x;
    float4 v=x[i];
    // Each of 4 warps owns one K block. The shared expert keeps its original one-scale-per-token path.
    if constexpr(RoutedOnly) return pack_group(v,q,scales,i,true);
    bool routed=blockIdx.x<(gridDim.x/total)*routes;
    float s=routed?group_scale128(v):peak_scale(block_peak<128>(peak4(v)));
    if(!(threadIdx.x&31)) scales[i/32]=s;
    q[i]=pack4(v,__frcp_rn(s));
}

// A warp still finds one FP32 scale over 128 channels and emits the same
// E4M3 bytes. The Gate epilogue already performed the BF16 rounding.
__global__ void quant_mid_bf16(const BF *x,int *q,float *scales) {
    int i=blockIdx.x*128+threadIdx.x;
    pack_group<true>(unpack4(x+i*4),q,scales,i,true);
}

__host__ __device__ inline bool warp_rows(int m) { return m>=1 && m<=2; }
#include "shared_cta.cuh"
#include "warp_decode.cuh"

struct Views {
    CUtensorMap x,routed,shared;
};

struct Simple {};

// Every lane in this warpgroup sees the same tile. The first 16 output
// rows use the same accumulator layout for m64n16 and m64n32.
template<int Rows,bool Block>
__device__ __forceinline__ void expert_product(float (&product)[Rows/2],unsigned at,int live) {
    if constexpr(Block && Rows==32) {
        if(live<=16) {
            float partial[8]={};
            multiply_tile(partial,at,at+8192);
            #pragma unroll
            for(int i=0;i<8;i++) product[i]=partial[i];
            return;
        }
    }
    multiply_tile(product,at,at+8192);
}

template<bool Gate,int Rows>
using Feed=std::conditional_t<!Gate && Rows>=16,Views,Simple>;

template<bool Gate,int Rows,bool Block,bool Extra=false,bool Verify=false,bool Compact=false,bool Packed=false>
__global__ __launch_bounds__(128)
void grouped(const int8_t *__restrict__ x,const float *xs,Panel experts,
             Panel shared,Workspace ws,const __grid_constant__ Feed<Gate,Rows> maps) {
    // Traverse expert groups first to interleave unused capacity with useful
    // CTAs, and keep adjacent tiles of the same expert near each other.
    constexpr bool transposed=Block && Rows==8;
    const int column=transposed?blockIdx.y:blockIdx.x;
    const int group=transposed?blockIdx.x:blockIdx.y;
    constexpr int K=Gate?hidden:width;
    constexpr int Outputs=Gate?2*width:hidden;
    constexpr int Size=(64+Rows)*128;
    if constexpr(Gate && Rows<=16) cudaTriggerProgrammaticLaunchCompletion();
    if constexpr(Extra) {
        static_assert(transposed);
        if(group>=ws.m*routes)
            return shared_tile<Gate>(ws,(group-ws.m*routes)*gridDim.y+column);
    }
    const int routed=ws.tiles[0].x;
    // The verify specialization always has a separate BF16 shared Down.
    // There are no FP8 common tiles or unrounded outputs in this grid.
    static_assert(!Verify || (Extra && Block && Rows==8));
    static_assert(!Packed || (Block && Rows==32));
    if constexpr(Verify || Packed) if(group>=routed) return;
    const bool common=!Verify && !Packed && group>=routed;
    const int start=(group-routed)*Rows;
    if(common && (ws.bf16_shared || start>=ws.m)) return;
    const int4 tile=common?make_int4(0,0,min(Rows,ws.m-start),0):ws.tiles[group+1];
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    auto sorted=[&](int row) {
        return common?ws.m*routes+start+row:tile.y+row;
    };
    auto input=[&](int row) {
        if constexpr(Gate) return common?start+row:ws.sorted[tile.y+row]/routes;
        return sorted(row);
    };
    auto output=[&](int row) {
        if constexpr(Gate) return sorted(row);
        return common?ws.m*routes+start+row:ws.sorted[tile.y+row];
    };
    const bool blocked=Block && !common;
    if constexpr(Block && Gate) {
        if(blocked) { x=routed_input(ws); xs=routed_scales(ws); }
    }
    const int8_t *src[(Rows+15)/16];
    #pragma unroll
    for(int j=0;j<Rows;j+=16) src[j/16]=x+input(min(j+int(threadIdx.x/8),tile.z-1))*K;
    const Panel weights=common?shared:experts;
    const int offset=tile.x*Outputs+column*(Gate?32:64);
    const int8_t *w=(Gate?weights.gu:weights.down)+size_t(offset)*K;
    const float *scale=(Gate?weights.gs:weights.ds)+(blocked?(offset/128)*(K/128):offset);
    const int local=warp*(Gate?8:16)+lane/4;
    const int col=column*(Gate?32:64)+local;
    float sg=blocked?1.f:scale[local],su=blocked?1.f:scale[local+(Gate?width:8)];
    extern __shared__ __align__(1024) int8_t storage[];
    auto base=static_cast<unsigned>(__cvta_generic_to_shared(storage));
    float d[Rows/2]={};
    // Only weights are independent of quant_mid128. Fill two K panels first.
    auto fetch=[&](int k) {
        int row=threadIdx.x/8,seg=threadIdx.x%8;
        unsigned at=base+k%down_depth*Size;
        #pragma unroll
        for(int i=0;i<64;i+=16) {
            stream_weight(at+swizzle(row+i,seg),w+(row+i)*width+k*128+seg*16);
        }
    };
    if constexpr(!Gate && Block && Rows==8) {
        #pragma unroll
        for(int i=0;i<down_depth;i++) fetch(i);
    }
    if constexpr(!Gate && Rows<=16) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    int2 destinations[(Rows+31)/32];
    #pragma unroll
    for(int k=0;k<Rows;k+=32) {
        int r=min(k+lane,tile.z-1);
        int source=input(r);
        destinations[k/32]={output(r),blocked?source:__float_as_int(xs[source*((Block && !Gate)?4:1)])};
    }
    // On short tiles each warp can cache every K scale before issuing the first MMA.
    float wg=0.f,wu=0.f;
    float xlo[2]={},xhi[2]={};
    if constexpr(Block && Rows==8) {
        if(blocked) {
            int part=lane%(K/128);
            wg=scale[part];
            wu=Gate?scale[(width/128)*(K/128)+part]:wg;
            #pragma unroll
            for(int r=0;r<2;r++) {
                int source=__shfl_sync(0xffffffff,destinations[0].y,(lane%4)*2+r);
                auto s=xs+source*(K/128)+(lane/4)%(K/128);
                xlo[r]=s[0];
                if constexpr(Gate) xhi[r]=s[8];
            }
        }
    }
    // Each warp fills two rows. Pad by one float to stagger bank indices.
    // The first stage barrier publishes the scales before accumulate().
    __shared__ float cache[Block && Rows>8 && Gate?Rows:1][17];
    if constexpr(Block && Rows>8 && Gate) {
        if(blocked) {
            wg=scale[lane%16];
            wu=scale[64+lane%16];
            #pragma unroll
            for(int i=0;i<Rows;i+=8) {
                int r=i+threadIdx.x/16;
                int k=threadIdx.x%16;
                int index=__shfl_sync(0xffffffff,destinations[i/32].y,r%32);
                cache[r][k]=xs[index*16+k];
            }
        }
    }
    // Down has four scales per row, so a warp holds eight rows per register.
    float midscale[Rows/8];
    if constexpr(Block && Rows>8 && !Gate) {
        if(blocked) {
            wg=scale[lane%4];
            #pragma unroll
            for(int i=0;i<Rows/8;i++) {
                int source=__shfl_sync(0xffffffff,destinations[i/4].y,(i%4)*8+lane/4);
                midscale[i]=xs[source*4+lane%4];
            }
        }
    }
    auto accumulate=[&](const float (&product)[Rows/2],int part) {
        if(blocked) {
            // All output columns in a CTA lie in one 128-row block per projection.
            float a=__shfl_sync(0xffffffff,wg,part);
            float b=Gate?__shfl_sync(0xffffffff,wu,part):a;
            #pragma unroll
            for(int i=0;i<Rows/8;i++) {
                #pragma unroll
                for(int r=0;r<2;r++) {
                    int row=i*8+(lane%4)*2+r;
                    float sx;
                    if constexpr(Rows==8) {
                        sx=__shfl_sync(0xffffffff,part<8?xlo[r]:xhi[r],(part%8)*4+lane%4);
                    } else if constexpr(Gate) {
                        sx=cache[row][part];
                    } else {
                        sx=__shfl_sync(0xffffffff,midscale[i],(row%8)*4+part);
                    }
                    d[4*i+r]=fmaf(product[4*i+r],sx*a,d[4*i+r]);
                    d[4*i+2+r]=fmaf(product[4*i+2+r],sx*b,d[4*i+2+r]);
                }
            }
        } else {
            #pragma unroll
            for(int i=0;i<Rows/2;i++) d[i]+=product[i];
        }
    };
    if constexpr(!Gate && Rows>=16) {
        constexpr int Steps=(Block || Compact) && Rows==32?prefill_depth:3;
        __shared__ uint64_t ready[Steps];
        unsigned bar=unsigned(__cvta_generic_to_shared(ready));
        auto load=[&](int slot,int p) {
            unsigned dst=base+Size*slot,addr=bar+slot*8;
            expect(addr,Size);
            tile_fetch(dst,common?&maps.shared:&maps.routed,p,offset,addr);
            tile_fetch(dst+8192,&maps.x,p,common?ws.m*routes+start:tile.y,addr);
        };
        if(!threadIdx.x) {
            #pragma unroll
            for(int i=0;i<Steps;i++)
                asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar+i*8):"memory");
            asm volatile("fence.proxy.async.shared::cta;" :::"memory");
            #pragma unroll
            for(int i=0;i<Steps-1;i++) load(i,128*i);
        }
        __syncthreads();
        #pragma unroll ((Block || Compact)?4:1)
        for(int p=0;p<4;p++) {
            int read=p%Steps;
            if(p+(Steps-1)<4 && !threadIdx.x) load((p+Steps-1)%Steps,(p+Steps-1)*128);
            await_tile(bar+read*8,(p/Steps)&1);
            unsigned addr=base+read*Size;
            float product[Rows/2]={};
            expert_product<Rows,Block>(product,addr,tile.z);
            if(p<4-Steps) __syncthreads();
            accumulate(product,p);
        }
    } else if constexpr(Block && !Gate && Rows==8) {
        auto copy=[&](int k) {
            int row=threadIdx.x/8,seg=threadIdx.x%8;
            unsigned at=base+k%down_depth*Size;
            if(row<8) copy16(at+8192+swizzle(row,seg),src[0]+k*128+seg*16,row<tile.z);
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        #pragma unroll
        for(int i=0;i<down_depth;i++) copy(i);
        #pragma unroll
        for(int i=0;i<4;i++) {
            asm volatile("cp.async.wait_group %0;" :: "n"(down_depth-1):"memory");
            __syncthreads();
            unsigned at=base+i%down_depth*Size;
            float product[4]={};
            multiply_tile(product,at,at+8192);
            accumulate(product,i);
            if(i+down_depth<4) {
                __syncthreads();
                fetch(i+down_depth);
                copy(i+down_depth);
            } else asm volatile("cp.async.commit_group;" ::: "memory");
        }
    } else if constexpr(Block && Gate && (Rows==8 || Rows==32)) {
        constexpr int Depth=Rows==8?gate_depth:prefill_depth;
        #pragma unroll
        for(int i=0;i<Depth-1;i++) {
            stage<true,Rows,true>(base+i*Size,w,src,i*128,tile.z);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        #pragma unroll
        for(int i=0;i<K/128;i++) {
            asm volatile("cp.async.wait_group %0;" :: "n"(Depth-2) : "memory");
            __syncthreads();
            int next=i+Depth-1;
            if(next<K/128) stage<true,Rows,true>(base+(next%Depth)*Size,w,src,next*128,tile.z);
            asm volatile("cp.async.commit_group;" ::: "memory");
            unsigned at=base+(i%Depth)*Size;
            float product[Rows/2]={};
            expert_product<Rows,Block>(product,at,tile.z);
            accumulate(product,i);
        }
    } else {
        #pragma unroll
        for(int j=0;j<2;j++) {
            stage<Gate,Rows,Block>(base+j*Size,w,src,j*128,tile.z);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        unsigned read=0,write=2*Size;
        #pragma unroll 1
        for(int p=0;p<K;p+=128) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            if(p+256<K) stage<Gate,Rows,Block>(base+write,w,src,p+256,tile.z);
            asm volatile("cp.async.commit_group;" ::: "memory");
            float product[Rows/2]={};
            multiply_tile(product,base+read,base+read+8192);
            accumulate(product,p/128);
            write=read;
            read=read==2*Size?0:read+Size;
        }
    }
    #pragma unroll
    for(int i=0;i<Rows/8;i++) {
        #pragma unroll
        for(int r=0;r<2;r++) {
            int row=i*8+(lane%4)*2+r;
            int index=__shfl_sync(0xffffffff,destinations[i/4].x,row&31);
            float s=blocked?1.f:__int_as_float(__shfl_sync(0xffffffff,destinations[i/4].y,row&31));
            float g=(d[4*i+r]*sg)*s,u=(d[4*i+2+r]*su)*s;
            if constexpr(Packed && Gate) {
                // Adjacent columns in a row belong to lanes 4 apart.
                // Exchange before masking so even the last tile has a full warp.
                float v=swiglu_value(rounded(g),rounded(u));
                float next=__shfl_xor_sync(0xffffffff,v,4);
                if(row<tile.z && !(lane&4))
                    reinterpret_cast<unsigned*>(ws.terms)[index*(width/2)+col/2]=hc80::pair(v,next);
            } else if constexpr(Packed) {
                // Same BF16 rounding as rounded(), without expanding each
                // result back to float in HBM. Lanes 4 apart hold columns
                // c,c+8 and c+1,c+9. Exchange before masking the tail rows.
                unsigned pair=hc80::pair(g,u);
                unsigned other=__shfl_xor_sync(0xffffffff,pair,4);
                int dest=index*(hidden/2)+col/2+(col&1)*4;
                if(row<tile.z)reinterpret_cast<unsigned*>(ws.terms)[dest]=
                    __byte_perm(pair,other,(lane&4)?0x3276:0x5410);
            } else if(row<tile.z) {
                if constexpr(Gate) {
                    ws.terms[index*width+col]=gated_product(g,u,Verify || ws.bf16_shared);
                } else {
                    ws.terms[index*hidden+col]=(Verify || ws.bf16_shared)?rounded(g):g;
                    ws.terms[index*hidden+col+8]=(Verify || ws.bf16_shared)?rounded(u):u;
                }
            }
        }
    }
}

enum class Packing { None, Down, Both };

template<int Rows,bool Block,bool Extra=false,bool Verify=false,bool Compact=false,Packing Pack=Packing::None>
inline cudaError_t launch(cudaStream_t stream,const int8_t *x,const float *xs,const int *ids,
                   Panel routed,Panel common,Workspace ws) {
    static_assert(!Compact || (!Block && Rows==32 && !Extra && !Verify));
    constexpr int size=3*(64+Rows)*128;
    constexpr int panel=(64+Rows)*128;
    constexpr int down_size=Block && Rows==8?down_depth*panel:(Block || Compact) && Rows==32?prefill_depth*panel:size;
    constexpr int gate_size=Block && Rows==8?gate_depth*panel:Block && Rows==32?prefill_depth*panel:size;
    if constexpr(size>=48*1024) {
        static const auto up=cudaFuncSetAttribute(grouped<true,Rows,Block>,cudaFuncAttributeMaxDynamicSharedMemorySize,size);
        if(up!=cudaSuccess)return up;
        static const auto down=cudaFuncSetAttribute(grouped<false,Rows,Block>,cudaFuncAttributeMaxDynamicSharedMemorySize,size);
        if(down!=cudaSuccess)return down;
    }
    Feed<false,Rows> maps{};
    if constexpr(Rows>=16) {
        if(describe(maps.x,ws.hq,ws.m*total,width,Rows)!=CUDA_SUCCESS ||
           describe(maps.routed,routed.down,256*hidden,width,64)!=CUDA_SUCCESS ||
           (!ws.bf16_shared && describe(maps.shared,common.down,hidden,width,64)!=CUDA_SUCCESS)) return cudaErrorInvalidValue;
    }
    int groups=tile_capacity(ws.m,Rows)+(ws.bf16_shared?0:(ws.m+Rows-1)/Rows);
    int count=ws.m*(ws.bf16_shared?routes:total);
    if(ids) q4_plan::plan<Rows><<<q4_plan::partitions<Rows>,q4_plan::workers<Rows>,0,stream>>>(
        ids,ws.sorted,ws.tiles,ws.m*routes);
    auto grid=[&](int columns) {
        if constexpr(Extra) return decode_grid(ws,groups,columns,columns==width/32);
        if constexpr(Block && Rows==8) return dim3(groups,columns);
        return dim3(columns,groups);
    };
    constexpr bool packed_mid=Pack==Packing::Both;
    constexpr bool packed_down=Pack!=Packing::None;
    grouped<true,Rows,Block,Extra,Verify,false,packed_mid><<<grid(width/32),128,gate_size,stream>>>(
        x,xs,routed,common,ws,{});
    auto values=reinterpret_cast<float4*>(ws.terms);
    auto quant=reinterpret_cast<int*>(ws.hq);
    if constexpr(Rows<=16) {
        auto kernel=ws.bf16_shared?quant_mid128<true,true>:(Block?quant_mid128<true>:quant_vec<1,true>);
        auto status=dependent(stream,count,128,0,kernel,values,quant,ws.hs);
        if(status!=cudaSuccess) return status;
        return dependent(stream,grid(hidden/64),128,down_size,grouped<false,Rows,Block,Extra,Verify>,ws.hq,ws.hs,routed,common,ws,maps);
    }
    if constexpr(Block) {
        if constexpr(packed_mid) quant_mid_bf16<<<count,128,0,stream>>>(reinterpret_cast<BF*>(values),quant,ws.hs);
        else if(ws.bf16_shared) quant_mid128<false,true><<<count,128,0,stream>>>(values,quant,ws.hs);
        else quant_mid128<false><<<count,128,0,stream>>>(values,quant,ws.hs);
    }
    else quant_vec<1><<<ws.m*total,128,0,stream>>>(values,quant,ws.hs);
    grouped<false,Rows,Block,false,false,Compact,packed_down><<<dim3(hidden/64,groups),128,down_size,stream>>>(
        ws.hq,ws.hs,routed,common,ws,maps);
    return cudaGetLastError();
}

#include "verify_moe.cuh"

inline cudaError_t execute(cudaStream_t stream,const int8_t *x,const float *xs,Routes plan,
                            const float *scores,const int8_t *gu,const float *gs,
                            const int8_t *down,const float *ds,float *y,int m,void *workspace,
                            const int8_t *shared_gu,const float *shared_gs,
                            const int8_t *shared_down,const float *shared_ds,const float *gate,
                            Reduction *pending) {
    if(!bytes(m) || !x || !xs || !plan.ids || (plan.prepared && m>(plan.block_input?32:8)) ||
       !scores || !gu || !gs || !down || !ds || !y ||
       !workspace || !gate || (plan.bf16_shared ? !plan.block_input :
         (!shared_gu || !shared_gs || !shared_down || !shared_ds)))
        return cudaErrorInvalidValue;
    const Panel expert{gu,gs,down,ds},shared{shared_gu,shared_gs,shared_down,shared_ds};
    if(plan.h20_prefill && (plan.block_input || !compact_prompt(m)))return cudaErrorInvalidValue;
    Workspace ws=layout(workspace,m,plan.block_input || plan.h20_prefill,plan.h20_batch);
    ws.bf16_shared=plan.bf16_shared;
    if(plan.join && !plan.bf16_shared) return cudaErrorInvalidValue;
    if(plan.input_ready && (plan.prepared || !plan.bf16_shared || !plan.join || m<=32))
        return cudaErrorInvalidValue;
    if(plan.extra.mid && (!plan.bf16_shared || m>32 || !plan.extra.down ||
                         (plan.extra.gu && !plan.extra.x) || plan.join)) return cudaErrorInvalidValue;
    ws.extra=plan.extra;
    const int *ids=plan.prepared?nullptr:plan.ids;
    if(plan.block_input && !plan.prepared && !plan.input_ready) {
        quant_input128<<<dim3(4,m),128,0,stream>>>(reinterpret_cast<const float4*>(plan.block_input),
                reinterpret_cast<int*>(routed_input(ws)),routed_scales(ws),plan.bf16_shared);
    }
    const bool packed_down=plan.input_ready && packed_batch(m,plan.h20_batch);
    auto dispatch=[&](auto mode) {
        constexpr bool Block=decltype(mode)::value;
        const int rows=tile_height(m,Block,plan.h20_batch);
        if constexpr(Block) {
            if(packed_down) {
                // Only larger prompts amortize exchanging the Gate columns.
                if(m>=512)return launch<32,true,false,false,false,Packing::Both>(stream,x,xs,ids,expert,shared,ws);
                return launch<32,true,false,false,false,Packing::Down>(stream,x,xs,ids,expert,shared,ws);
            }
            if(plan.verify4_grouped && m==4 && plan.bf16_shared && plan.extra.mid && !plan.extra.gu) {
                if(plan.h20_verify4) return verify4::run(stream,expert,ws);
                return launch<8,true,true,true>(stream,x,xs,ids,expert,shared,ws);
            }
            if(plan.extra.mid) return launch<8,true,true>(stream,x,xs,ids,expert,shared,ws);
        }
        if(rows==8) return launch<8,Block>(stream,x,xs,ids,expert,shared,ws);
        if(rows==16) return launch<16,Block>(stream,x,xs,ids,expert,shared,ws);
        if constexpr(!Block) {
            if(plan.h20_prefill) return launch<32,false,false,false,true>(stream,x,xs,ids,expert,shared,ws);
            if(rows==48) return launch<48,false>(stream,x,xs,ids,expert,shared,ws);
            if(rows==64) return launch<64,false>(stream,x,xs,ids,expert,shared,ws);
            if(rows==96) return launch<96,false>(stream,x,xs,ids,expert,shared,ws);
        }
        return launch<32,Block>(stream,x,xs,ids,expert,shared,ws);
    };
    if(plan.h20_row && (plan.block_input || !warp_rows(m))) return cudaErrorInvalidValue;
    const int *direct=plan.prepared?ws.sorted:plan.ids;
    auto status=plan.h20_row?launch_row_warp(stream,x,xs,direct,expert,shared,ws)
        :plan.block_input && warp_rows(m)?launch_warp(stream,x,xs,direct,expert,shared,ws,plan.warp_mid)
        :plan.block_input?dispatch(std::true_type{}):dispatch(std::false_type{});
    if(status!=cudaSuccess)return status;
    if(plan.join) {
        status=cudaStreamWaitEvent(stream,plan.join);
        if(status!=cudaSuccess) return status;
    }
    Reduction result{reinterpret_cast<const float4*>(ws.terms),scores,gate,plan.bf16_shared,packed_down};
    if(pending) *pending=result;
    else reduce<<<m*2,256,0,stream>>>(result,reinterpret_cast<float4*>(y),m);
    return cudaGetLastError();
}

}
