#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/routing.cuh"

int main() {
    constexpr int rows=33;
    Buffer<float> logits(rows*256),x(rows*2048),scores(rows*10),reference(rows*10);
    Buffer<BF> w(2048);
    Buffer<int8_t> expected(x.n),packed(x.n),memory(hopper::experts::bytes(rows));
    Buffer<int> ids(rows*8);
    Buffer<int8_t> grouped(rows*2048);
    Buffer<float> scales(rows*16);
    for(size_t i=0;i<w.n;i++)w[i]=BF(sample(37+i));
    for(size_t i=0;i<x.n;i++)x[i]=sample(89101+i);
    for(int m:{1,2,3,4,5,6,7,8,9,12,15,16,17,23,24,29,31,32,33}) {
        for(int kind=0;kind<3;kind++) {
            for(size_t i=0;i<logits.n;i++)
                logits[i]=kind==1?(i%2?0.f:-0.f):kind==2 && i%256<5?4.f:sample(i+239);
            router<<<a100_route_grid(m),256>>>(logits.p,ids.p,reference.p,x.p,w.p,
                                             reference.p+m*8,expected.p,reference.p+m*9);
            auto ws=hopper::experts::layout(memory.p,m);
            bool planned=hopper::route_plan(nullptr,logits.p,scores.p,x.p,w.p,scores.p+m*8,packed.p,scores.p+m*9,ws);
            if(planned!=(m<=8))return 9;
            check_cuda(cudaDeviceSynchronize());
            if(!planned) {
                bool medium=hopper::route_plan(nullptr,logits.p,scores.p,x.p,w.p,scores.p+m*8,
                                               packed.p,scores.p+m*9,ws,true);
                if(medium!=(m<=32)) return 14;
                if(!medium) continue;
                check_cuda(cudaDeviceSynchronize());
            }
            for(int i=0;i<m*10;i++)near(scores[i],reference[i],0,"route",m,i);
            for(int i=0;i<m*2048;i++)if(expected[i]!=packed[i])return 3;
            std::array<int,rows*8> used{};
            int n=ws.tiles[0].x,offset=0,last=-1;
            if(n<1 || n>m*8)return 4;
            for(int i=1;i<=n;i++) {
                auto v=ws.tiles[i];
                if(v.x<last || v.x>=256 || v.z<1 || v.z>8 || v.y!=offset)return 5;
                last=v.x;
                for(int j=0;j<v.z;j++) {
                    if(offset>=m*8)return 6;
                    int rank=ws.sorted[offset++];
                    if(rank<0 || rank>=m*8 || used[rank]++ || ids[rank]!=v.x)return 7;
                }
            }
            if(offset!=m*8)return 8;
            if(m<=2) {
                if(!hopper::route_plan(nullptr,logits.p,scores.p,x.p,w.p,scores.p+m*8,
                                       packed.p,scores.p+m*9,ws,false,true))return 20;
                check_cuda(cudaDeviceSynchronize());
                for(int j=0;j<m*8;j++)if(ws.sorted[j]!=ids[j])return 21;
                for(int i=0;i<m*10;i++)near(scores[i],reference[i],0,"row direct",m,i);
                for(int i=0;i<m*2048;i++)if(expected[i]!=packed[i])return 22;
            }
            // Compare the fused path against the independent input kernel, including byte rounding.
            hopper::experts::quant_input128<<<dim3(4,m),128>>>(
                reinterpret_cast<const float4*>(x.p),reinterpret_cast<int*>(grouped.p),scales.p);
            if(!hopper::route_plan(nullptr,logits.p,scores.p,x.p,w.p,scores.p+m*8,
                                   packed.p,scores.p+m*9,ws,true))return 10;
            check_cuda(cudaDeviceSynchronize());
            for(int i=0;i<m*10;i++)near(scores[i],reference[i],0,"block route",m,i);
            if(hopper::experts::warp_rows(m)!=(m<=2))return 15;
            if(m<=2) {
                // Warp decode consumes the original Top-8 order, including ties.
                for(int j=0;j<m*8;j++) if(ws.sorted[j]!=ids[j])return 12;
            } else {
                // Each routed slot must occur once in its selected expert's tile.
                used.fill(0);
                offset=0;
                if(ws.tiles[0].x!=n)return 13;
                for(int i=1;i<=n;i++) {
                    auto v=ws.tiles[i];
                    if(v.z<1 || v.z>8 || v.y!=offset)return 16;
                    for(int j=0;j<v.z;j++) {
                        if(offset>=m*8)return 17;
                        int rank=ws.sorted[offset++];
                        if(rank<0 || rank>=m*8 || used[rank]++ || ids[rank]!=v.x)return 18;
                    }
                }
                if(offset!=m*8)return 19;
            }
            for(int i=0;i<m*2048;i++)if(grouped[i]!=hopper::experts::routed_input(ws)[i])return 11;
            for(int i=0;i<m*16;i++)near(hopper::experts::routed_scales(ws)[i],scales[i],0,"block scale",m,i);
        }
        if(m<=32)printf("exact route selection, shared gate, FP8 scales and packed indices at %d rows\n",m);
    }
}
