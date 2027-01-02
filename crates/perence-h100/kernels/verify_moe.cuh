#pragma once

// Included inside hopper::experts. Only the four-row H20 verifier enters
// here. One tile per distinct expert, with up to four rows in token order.
namespace verify4 {

constexpr int groups=4*routes;
constexpr int panel=(64+8)*128;
// Dispatch adjacent channel tiles of the same expert together. This
// changes only CTA assignment, never the order of experts or dot products.
constexpr int gate_run=2,down_run=8;
constexpr int stages=6;
constexpr int gate_bytes=stages*panel;
constexpr int down_bytes=2*8192+4*1024;
static_assert(hidden==2048 && width==512 && groups==32);

__global__ __launch_bounds__(128) void gate_up(Panel p,Workspace w) {
    // Wait for the router before advertising work to the next grid. Its
    // independent BF16 CTAs need the shared activation from that router.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    cudaTriggerProgrammaticLaunchCompletion();
    int group=blockIdx.x/gate_run,column=blockIdx.y*gate_run+blockIdx.x%gate_run;
    if(group>=w.tiles[0].x) return;
    int4 tile=w.tiles[group+1];
    int warp=threadIdx.x/32,lane=threadIdx.x%32,token=lane%4;
    // The nth set bit gives the nth original rank. This avoids waiting
    // for a second global read before issuing the activation copies.
    auto source=[&](int t) {
        unsigned mask=unsigned(tile.w);
        int rank=min(t,tile.z-1);
        unsigned a=mask&(mask-1),b=a&(a-1),c=b&(b-1);
        unsigned bits=rank<2?(rank?a:mask):(rank==2?b:c);
        return (__ffs(bits)-1)/routes;
    };
    int offset=tile.x*(2*width)+column*16;
    auto weights=p.gu+offset*hidden;
    auto input=routed_input(w)+source(threadIdx.x/16)*hidden;
    // Warp pairs cover eight channels each, Gate in the even warp and Up
    // in the odd warp. The two halves of each warp's M tile use different
    // K blocks. The matching B columns are 2*token and 2*token+1.
    auto sw=p.gs+(offset/128)*16+(warp%2)*64+2*(lane/4);
    auto sx=routed_scales(w)+source(token)*16+2*(lane/4);
    float even=sw[0]*sx[0],odd=sw[1]*sx[1];
    extern __shared__ __align__(1024) int8_t storage[];
    auto base=static_cast<unsigned>(__cvta_generic_to_shared(storage));
    auto fetch=[&](int i) {
        unsigned at=base+i%stages*panel;
        // Sixteen lanes read a contiguous pair of 128-byte blocks.
        int segment=threadIdx.x%8,part=threadIdx.x/8%2;
        int k=(2*i+part)*128+segment*16;
        #pragma unroll
        for(int j=0;j<4;j++) {
            int row=j*16+threadIdx.x/16+part*8;
            int ch=j/2*8+threadIdx.x/16+j%2*width;
            stream_weight(at+swizzle(row,segment),weights+ch*hidden+k);
        }
        if(threadIdx.x<64) {
            int row=threadIdx.x/8;
            copy16(at+8192+swizzle(row,segment),input+k,row/2<tile.z);
        }
    };
    // Six panels form a ring. Two feed the tensor cores, two are in
    // flight, and two slots are available for the next copies. Wait for
    // both WGMMA groups before recycling either of their slots.
    #pragma unroll
    for(int i=0;i<4;i++) {
        fetch(i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    float sum=0.f;
    #pragma unroll
    for(int step=0;step<8;step+=2) {
        asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for(int j=0;j<2;j++) {
            int next=step+j+4;
            if(next<8) fetch(next);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        float d[2][4]={};
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for(int j=0;j<2;j++) {
            unsigned at=base+(step+j)%stages*panel;
            #pragma unroll
            for(int k=0;k<4;k++)
                multiply64(d[j],descriptor(at+k*32),descriptor(at+8192+k*32));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        // Keep only the matching K pairs and apply all 16 block scales
        // in checkpoint order, including the intermediate FP32 rounding.
        #pragma unroll
        for(int j=0;j<2;j++) {
            int lane_id=4*(step+j)+token;
            sum=fmaf(d[j][0],__shfl_sync(0xffffffff,even,lane_id),sum);
            sum=fmaf(d[j][3],__shfl_sync(0xffffffff,odd,lane_id),sum);
        }
    }
    __shared__ float up[64];
    int slot=warp/2*32+lane;
    if(warp%2) up[slot]=sum;
    __syncthreads();
    if(!(warp%2) && token<tile.z) {
        int col=column*16+warp/2*8+lane/4;
        w.terms[(tile.y+token)*width+col]=gated_product(sum,up[slot],true);
    }
}

// The shared expert has no routed input or group ID. Its 256 Down tiles
// read only the earlier BF16 projection and write the last four output
// rows. They can run while the 32 quantizers wait for routed Gate/Up.
__global__ void quant_shared(Workspace w) {
    cudaTriggerProgrammaticLaunchCompletion();
    if(blockIdx.x>=groups) {
        shared_down_tile<false>(w,blockIdx.x-groups);
        asm volatile("griddepcontrol.wait;" ::: "memory");
        return;
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int i=blockIdx.x*128+threadIdx.x;
    auto v=reinterpret_cast<const float4*>(w.terms)[i];
    pack_group(v,reinterpret_cast<int*>(w.hq),w.hs,i,true);
}

__global__ __launch_bounds__(128) void down(Panel p,Workspace w) {
    int group=blockIdx.x/down_run,column=blockIdx.y*down_run+blockIdx.x%down_run;
    if(group>=w.tiles[0].x) return;
    int4 tile=w.tiles[group+1];
    int t=threadIdx.x,lane=t%32,warp=t/32;
    int offset=tile.x*hidden+column*64;
    auto weights=p.down+offset*width;
    extern __shared__ __align__(1024) int8_t storage[];
    auto base=static_cast<unsigned>(__cvta_generic_to_shared(storage));
    // Keep all four activation panels resident. Recycle the two 8 KiB
    // weight slots only after all four warps have consumed both panels.
    unsigned activations=base+2*8192;
    int seg=t%8;
    auto fetch=[&](int start) {
        #pragma unroll
        for(int j=0;j<8;j++) {
            int r=t/8+(j%4)*16,k=j/4;
            stream_weight(base+k*8192+swizzle(r,seg),weights+r*width+(start+k)*128+seg*16);
        }
    };
    fetch(0);
    int r0=tile.y+min(lane%2*2,tile.z-1);
    int r1=tile.y+min(lane%2*2+1,tile.z-1);
    int dst0=w.sorted[r0],dst1=w.sorted[r1];
    auto ds=reinterpret_cast<const float4*>(p.ds)[offset/128];
    int part=lane/8;
    auto x=w.hq+(tile.y+min(warp,tile.z-1))*width;
    // No reads from hq or hs before the quantization grid finishes.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    copy16(activations+part*1024+swizzle(warp,seg),x+lane*16,warp<tile.z);
    copy16(activations+part*1024+swizzle(warp+4,seg),x+lane*16,false);
    asm volatile("cp.async.commit_group;" ::: "memory");
    auto scales=reinterpret_cast<const float4*>(w.hs);
    auto sa=scales[r0],sb=scales[r1];
    float lo[4]={ds.x*sa.x,ds.y*sa.y,ds.z*sa.z,ds.w*sa.w};
    float hi[4]={ds.x*sb.x,ds.y*sb.y,ds.z*sb.z,ds.w*sb.w};

    float v[4]={};
    #pragma unroll
    for(int step=0;step<4;step+=2) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        float d[2][4]={};
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for(int j=0;j<2;j++) {
            #pragma unroll
            for(int k=0;k<4;k++) {
                auto a=descriptor(base+j*8192+32*k);
                auto b=descriptor(activations+(step+j)*1024+32*k);
                multiply64(d[j],a,b);
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        if(!step) {
            __syncthreads();
            fetch(2);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        #pragma unroll
        for(int j=0;j<2;j++) {
            v[0]=fmaf(d[j][0],lo[step+j],v[0]);
            v[1]=fmaf(d[j][1],hi[step+j],v[1]);
            v[2]=fmaf(d[j][2],lo[step+j],v[2]);
            v[3]=fmaf(d[j][3],hi[step+j],v[3]);
        }
    }
    int col=column*64+warp*16+lane/4;
    if(lane%4*2<tile.z) {
        w.terms[dst0*hidden+col]=rounded(v[0]);
        w.terms[dst0*hidden+col+8]=rounded(v[2]);
    }
    if(lane%4*2+1<tile.z) {
        w.terms[dst1*hidden+col]=rounded(v[1]);
        w.terms[dst1*hidden+col+8]=rounded(v[3]);
    }
}

inline cudaError_t run(cudaStream_t s,Panel p,Workspace w) {
    static const auto init=cudaFuncSetAttribute(gate_up,cudaFuncAttributeMaxDynamicSharedMemorySize,gate_bytes);
    if(init!=cudaSuccess) return init;
    auto status=dependent(s,dim3(groups*gate_run,width/(16*gate_run)),128,gate_bytes,gate_up,p,w);
    if(status!=cudaSuccess) return status;
    status=dependent(s,groups+hidden/8,128,0,quant_shared,w);
    if(status!=cudaSuccess) return status;
    return dependent(s,dim3(groups*down_run,hidden/(64*down_run)),128,down_bytes,down,p,w);
}

}
