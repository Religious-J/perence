// Compare packed GDN against the original FP32 staging path, including
// post-prompt convolution history, all recurrent states and verifier inputs.
#include "check.cuh"
#include "../../perence-a100/kernels/delta.cuh"
#include "../kernels/packed_prefill.cuh"

namespace {
constexpr int Max=6656,Slots=6,Layers=2;
constexpr int State=Slots*Layers*32*128*128,History=Slots*3*8192;

__global__ void fill(BF *b,float *x,int n,unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned v=(i+seed)*0x85ebca6b;
    v=((v>>16)^v)*0xc2b2ae35;
    BF y=BF((int(v>>16)-32768)*0x1p-18f);
    if(b)b[i]=y;
    if(x)x[i]=float(y);
}
__global__ void equal(const float *a,const float *b,int n,int *first) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && (!isfinite(a[i]) || __float_as_uint(a[i])!=__float_as_uint(b[i])))atomicMin(first,i);
}
}
int main() {
    cudaStream_t s;
    check_cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Buffer<Row> rows(Max);
    Buffer<int2> spans(Slots);
    Buffer<BF> raw(Max*12288),w(8192*4);
    Buffer<float> x(Max*12288),side(Max*64),mixed(Max*4096),aux(Max*8192);
    Buffer<float> a(State),b(State),prev(History),next(History),old(Max*4096),out(Max*4096);
    Buffer<unsigned char> workspace(delta_bytes(Max));
    Buffer<int> err(1);
    struct Case {int verify,groups,width;};
    for(Case c : {Case{0,2,1024},Case{7,1,1024},Case{64,2,512},
                  Case{188,3,608},Case{256,4,512},Case{512,2,1024},
                  Case{0,3,1024},Case{96,4,1024},Case{256,5,768},Case{512,6,1024}}) {
        const int n=c.verify,len=c.width,total=len*c.groups,m=total+n;
        for(int j=0;j<c.groups;j++){
            spans[j]={j*len,len};
            for(int k=0;k<len;k++)rows[n+j*len+k]={(j*5+3)%Slots,k+23,k,0,0,0,-1,0};
        }
        for(int seed:{17,591}) {
            fill<<<m*48,256,0,s>>>(raw.p,x.p,m*12288,seed);
            fill<<<128,256,0,s>>>(w.p,nullptr,8192*4,seed+1);
            fill<<<(m+3)/4,256,0,s>>>(nullptr,side.p,m*64,seed+2);
            fill<<<State/256,256,0,s>>>(nullptr,a.p,State,seed+3);
            fill<<<History/256,256,0,s>>>(nullptr,prev.p,History,seed+4);
            check_cuda(cudaMemcpyAsync(b.p,a.p,State*4,cudaMemcpyDeviceToDevice,s));
            check_cuda(cudaMemcpyAsync(next.p,prev.p,History*4,cudaMemcpyDeviceToDevice,s));
            auto *r=rows.p+n;
            if(c.groups>1) {
                packed_conv(s,r,spans.p,c.groups,len,x.p+n*12288,w.p,prev.p,aux.p);
                packed_delta<Layers>(s,r,spans.p,c.groups,len,aux.p,side.p+n*64,w.p,w.p+64,
                                     a.p,old.p,workspace.p);
            } else fast_gdn<Layers>(s,r,1,len,x.p+n*12288,w.p,prev.p,aux.p,side.p+n*64,
                                    w.p,w.p+64,a.p,old.p,workspace.p);
            check_cuda(cudaMemsetAsync(aux.p,0xff,total*8192*4,s));
            if(n)hopper::expand_verify<<<n*12,256,0,s>>>(raw.p,mixed.p);
            hopper::packed_gdn<Layers>(s,r,c.groups,len,raw.p+n*12288,side.p+n*64,
                    w.p,w.p+64,w.p,next.p,b.p,aux.p,out.p,workspace.p);
            auto same=[&](const float *ref,const float *got,int count,const char *label) {
                check_cuda(cudaMemsetAsync(err.p,0x7f,4,s));
                equal<<<(count+255)/256,256,0,s>>>(ref,got,count,err.p);
                check_cuda(cudaStreamSynchronize(s));
                if(err[0]<count){
                    std::fprintf(stderr,"FAIL %s n=%d pack=%dx%d first=%d\n",label,n,c.groups,len,err[0]);
                    std::exit(1);
                }
            };
            if(n)same(x.p,mixed.p,n*12288,"verify input");
            same(prev.p,next.p,History,"history");
            same(a.p,b.p,State,"state");
            same(old.p,out.p,total*4096,"GDN output");
        }
        std::printf("PASS GDN verify=%d pack=%dx%d\n",n,c.groups,len);
    }
    check_cuda(cudaStreamDestroy(s));
}
