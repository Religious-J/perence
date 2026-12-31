// Compare the verifier's projection input, residual and normalized output bitwise.
#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/prompt.cuh"
#include "../kernels/experts.cuh"
#include "../kernels/history.cuh"
#include "../kernels/gate.cuh"
#include "../../perence-a100/kernels/machine.cuh"
#include "../kernels/bf_decode.cuh"

template<class T>
static void equal_bits(const char *what,const Buffer<T> &a,const Buffer<T> &b) {
    for(size_t i=0;i<a.n;i++) {
        if(!std::isfinite(float(a.p[i])) || std::memcmp(a.p+i,b.p+i,sizeof(T))) {
            std::fprintf(stderr,"%s i=%zu ref=%a got=%a\n",what,i,float(a.p[i]),float(b.p[i]));
            std::exit(3);
        }
    }
}

int main() {
    Device d;
    check(cublasCreate(&d.handle));
    Buffer<BF> w(2048*4096),norm(8192),kv(4608*1024);
    Buffer<int8_t> qkv8(kv.n);
    Buffer<float> scales(4608*4);
    for(size_t i=0;i<w.n;i++) w[i]=BF(sample(3*i+19)*.025f);
    for(size_t i=0;i<norm.n;i++) norm[i]=BF(sample(i+3));
    for(size_t i=0;i<kv.n;i++) {
        kv[i]=BF(sample(i+99));
        qkv8[i]=e4(float(kv[i]));
    }
    std::fill_n(scales.p,scales.n,1.f);
    Matrix mat{nullptr,nullptr,2048,4096,false,w.p};
    for(int m:{2,3,4}) for(int mode:{0,1,2,3,4,5,6}) {
        Buffer<Row> rows(m);
        Buffer<int> pages(4096),top(m*512);
        for(int i=0;i<18;i++) pages[i]=(i*5+1)%18;
        // Both dense/sparse boundary crossings and 32-way sparse merges.
        int first=mode>=5?4094:mode>=3?2050:255;
        for(int i=0;i<m;i++) {
            rows[i]={0,first+i,first+i,1,0,0,-1,0};
            for(int j=0;j<512;j++) top[i*512+j]=mode>=5?2*j:511-j;
        }
        Buffer<float> qkv(m*12288),raw(m*4096),inj(4*m),scratch(m*16*32*258);
        Buffer<float> res(m*8192),res2(m*8192),out(m*8192),out2(m*8192),g(m*4096);
        Buffer<float> y(m*2048),y2(m*2048);
        Buffer<BF> x(m*4096),x2(m*4096),packed(m*8192),packed2(m*8192);
        d.bf_input=x.p;
        for(size_t i=0;i<qkv.n;i++) qkv[i]=sample(i+17*m);
        for(size_t i=0;i<raw.n;i++) raw[i]=sample(9*i+13*m);
        for(size_t i=0;i<inj.n;i++) inj[i]=sample(17*i+3);
        for(size_t i=0;i<res.n;i++) res[i]=res2[i]=sample(i+31);
        auto attention=[&](auto cache) {
            if(mode>=3)
                launch_attention(nullptr,rows.p,pages.p,qkv.p,raw.p,cache,top.p,g.p,m,m,2048,scratch.p);
            else
                sparse80::short_attention(nullptr,rows.p,pages.p,qkv.p,raw.p,cache,top.p,g.p,m,scratch.p);
            sparse80::split_grouped(nullptr,rows.p,pages.p,qkv.p,raw.p,cache,top.p,x2.p,m,scratch.p,
                                    mode>=3?0:4);
        };
        if(!mode) {
            delta_norm<<<dim3(8,m),128>>>(raw.p,qkv.p,norm.p,g.p);
            hopper::delta_pack_rows<<<dim3(8,m),128>>>(raw.p,qkv.p,norm.p,x2.p);
        } else if(mode%2) attention(kv.p);
        else attention(hopper::History{qkv8.p,scales.p});
        d.linear(g.p,mat,y.p,m);
        d.gemm_bf(x2.p,w.p,y2.p,m,2048,4096);
        hc80::norm<true><<<dim3(4,m),512>>>(res.p,norm.p,out.p,packed.p,y.p,inj.p);
        hc80::norm<true,false,0,false,false,true><<<dim3(4,m),512>>>(
            res2.p,norm.p,out2.p,packed2.p,y2.p,inj.p);
        check_cuda(cudaGetLastError());
        check_cuda(cudaDeviceSynchronize());
        equal_bits("projection input",x,x2);
        equal_bits("residual",res,res2);
        equal_bits("normalized",out,out2);
        equal_bits("packed",packed,packed2);
        std::printf("PASS m=%d pos=%d %s bitwise\n",m,first,!mode?"GDN":mode%2?"QSA BF16 KV":"QSA FP8 KV");
    }
}
