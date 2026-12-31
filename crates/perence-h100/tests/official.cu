#include "check.cuh"
#include "../kernels/experts.cuh"

// A single nonzero column in each projection. The routed contribution
// is SiLU(1)*1, the BF16 shared output is 2 and its sigmoid gate is 1/2.
int main() {
    using namespace hopper::experts;
    Buffer<int8_t> w(2*width*hidden), down(hidden*width);
    Buffer<float> s(128), d(64);
    std::fill_n(w.p,w.n,0);
    std::fill_n(down.p,down.n,0);
    for(int j=0;j<2*width;j++) w[j*hidden]=e4(1);
    for(int j=0;j<hidden;j++) down[j*width]=e4(1);
    std::fill_n(s.p,s.n,1.f);
    std::fill_n(d.p,d.n,1.f);
    Buffer<BF> gu_bf(2*width*hidden),down_bf(hidden*width),mid(32*width);
    std::fill_n(gu_bf.p,gu_bf.n,BF(0.f));
    std::fill_n(down_bf.p,down_bf.n,BF(0.f));
    for(int j=0;j<2*width;j++) gu_bf[j*hidden]=BF(1.f);
    for(int j=0;j<hidden;j++) down_bf[j*width]=BF(2.f);
    for(int m:{1,2,3,8,9,16,17,31,32,33,113,193,512,1024}) {
        Buffer<unsigned char> temp(bytes(m)+256);
        Buffer<int8_t> q(m*hidden);
        Buffer<int> ids(m*routes);
        Buffer<float> x(m*hidden),xs(m),out(m*hidden),gate(m),scores(m*routes);
        std::fill_n(x.p,x.n,1.f);
        std::fill_n(gate.p,gate.n,0.f);
        std::fill_n(scores.p,scores.n,1.f/routes);
        std::fill_n(ids.p,ids.n,0);
        std::fill_n(temp.p,temp.n,0xcd);
        auto ws=layout(temp.p,m,true);
        auto shared=ws.terms+m*routes*hidden;
        std::fill_n(shared,m*hidden,2.f);
        Routes plan{ids.p,false,x.p};
        plan.bf16_shared=true;
        Reduction pending{};
        check_cuda(execute(nullptr,q.p,xs.p,plan,scores.p,w.p,s.p,down.p,d.p,out.p,m,temp.p,
                          nullptr,nullptr,nullptr,nullptr,gate.p,&pending));
        reduce<<<m*2,256>>>(pending,reinterpret_cast<float4*>(out.p),m);
        check_cuda(cudaDeviceSynchronize());
        for(int j=0;j<m*hidden;j++) {
            near(shared[j],2.f,0,"shared overwrite",j/hidden,j%hidden);
            near(out[j],1.734375f,0.008,"shared plus routed",j/hidden,j%hidden);
        }
        // Exercise the independent CTA ranges with all eight slots
        // hitting expert zero, including partial tiles and alignment edges.
        if(m<=33) {
            for(bool full:{true,false}) {
                plan.extra={x.p,full?gu_bf.p:nullptr,down_bf.p,mid.p};
                std::fill_n(mid.p,mid.n,BF(full?0.f:1.f));
                std::fill_n(shared,m*hidden,-1.f);
                auto rc=execute(nullptr,q.p,xs.p,plan,scores.p,w.p,s.p,down.p,d.p,out.p,m,temp.p,
                                nullptr,nullptr,nullptr,nullptr,gate.p,nullptr);
                if(m==33) {
                    if(rc!=cudaErrorInvalidValue) return 6;
                    continue;
                }
                check_cuda(rc);
                check_cuda(cudaDeviceSynchronize());
                for(int j=0;j<m*hidden;j++) {
                    near(shared[j],full?1.4609375f:2.f,0,"shared CTA",j/hidden,j%hidden);
                    near(out[j],full?1.4609375f:1.734375f,0.008,"CTA reduce",j/hidden,j%hidden);
                }
            }
        }
        for(size_t i=bytes(m);i<temp.n;i++) if(temp[i]!=0xcd) return 5;
        printf("official m=%d passed\n",m);
    }
}
