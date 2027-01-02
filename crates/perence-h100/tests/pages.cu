#include "check.cuh"
#define PERENCE_HOPPER
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../kernels/history.cuh"
#include "../../perence-a100/kernels/pages.cuh"

static int test_busy_pages() {
    for(bool fp8:{false,true}) {
        PageMemory pages;
        pages.init(384,fp8);
        IndexMemory index;
        index.init(384);
        const size_t unit=(fp8?160ull:320ull)<<20;
        const size_t scales=fp8?16ull<<20:0;
        const size_t ix=10ull<<20;
        int ids[]={0,64,192,256,320};
        pages.keep_busy(true);
        index.keep_busy(true);
        if(pages.mapped() || index.mapped())return 11;
        pages.acquire(ids,nullptr,5);
        index.acquire(ids,nullptr,5);
        pages.release(ids,5);
        index.release(ids,5);
        if(pages.mapped()!=unit*4+scales || index.mapped()!=ix*4)return 12;
        int pinned[]={192,201};
        pages.acquire(pinned,nullptr,2);
        index.acquire(pinned,nullptr,2);
        pages.release(pinned,1);
        index.release(pinned,1);
        pages.keep_busy(false);
        index.keep_busy(false);
        if(pages.mapped()!=unit*2+scales || index.mapped()!=ix*2)return 13;
        pages.release(pinned+1,1);
        index.release(pinned+1,1);
        if(pages.mapped()!=unit+scales || index.mapped()!=ix)return 14;
        bool refused=false;
        try {pages.release(pinned,1);}
        catch(const std::runtime_error &) {refused=true;}
        if(!refused)return 15;
    }
    for(int n:{21,22,63,64,70}) {
        SlotMemory<unsigned char,2ull<<20> pool;
        pool.init(n);
        for(int i=0;i<20;i++) {
            pool.acquire(i);
            pool.release(i);
        }
        const size_t unit=2ull<<20;
        if(pool.mapped()!=20*unit)return 16;
        pool.keep_busy(true);
        if(!pool.acquire(20))return 17;
        pool.release(20);
        if(pool.active(20) || pool.mapped()!=unit*std::min(n,24))return 18;
        if(n>64) {
            pool.acquire(64);
            pool.release(64);
            if(pool.mapped()!=unit*24)return 19;
        }
        if(n>21) {
            if(!pool.acquire(21) || pool.acquire(21))return 20;
            pool.keep_busy(false);
            if(!pool.active(21) || pool.mapped()!=unit*std::min(n,24))return 21;
            pool.release(21);
        }
        pool.keep_busy(false);
        if(pool.mapped()!=20*unit)return 22;
    }
    return 0;
}

int main() {
    check_cuda(cudaSetDevice(0));
    if(int result=test_busy_pages())return result;
    for(bool fp8:{true,false}) {
        PageMemory headroom;
        auto tail=static_cast<int8_t*>(headroom.init(4160,fp8));
        int ids[]={4095,4096,4159},offsets[3]={};
        headroom.acquire(ids,offsets,3);
        if(headroom.mapped()>=(1ull<<30))return 7;
        for(int i=0;i<3;i++) {
            size_t pos=size_t(offsets[i]+9*64)*256;
            check_cuda(cudaMemset(tail+pos*(fp8?1024:2048),i+1,256*(fp8?1024:2048)));
            if(fp8)check_cuda(cudaMemset(headroom.scales()+pos*4,1,256*4*sizeof(float)));
        }
        check_cuda(cudaDeviceSynchronize());
        headroom.release(ids,3);
        bool refused=false;
        int invalid=4160;
        try {headroom.acquire(&invalid,nullptr,1);}
        catch(const std::runtime_error &) {refused=true;}
        if(!refused) return 8;
    }
    for(bool fp8:{true,false}) {
        PageMemory pages;
        auto data=static_cast<BF*>(pages.init(129,fp8));
        auto scales=pages.scales();
        if(bool(scales)!=fp8) return 1;
        size_t expected=3ull*64*256*10*1024*(fp8?1:2);
        if(pages.reserved()!=expected+(fp8?(16u<<20):0u) || pages.mapped()!=0) return 2;
        int ids[]={1,63,64,128},offsets[4]={};
        pages.acquire(ids,offsets,4);
        if(pages.mapped()!=pages.reserved()) return 3;
        for(int i=0;i<4;i++) {
            int offset=offsets[i];
            if(offset!=vmm80::base_page(ids[i])) return 4;
            for(int j=0;j<10;j++) {
                size_t token=(offset+64*j)*256;
                check_cuda(cudaMemset(data+token*(fp8?512:1024),0x30+i,256*1024*(fp8?1:2)));
                if(fp8) check_cuda(cudaMemset(scales+token*4,0x40+i,256*16));
            }
        }
        check_cuda(cudaDeviceSynchronize());
        pages.release(ids,4);
        if(pages.mapped()!=expected/3+(fp8?(16u<<20):0u)) return 5;
        printf("fp8=%d reserved=%zu retained=%zu peak=%zu\n",fp8,pages.reserved(),pages.mapped(),pages.high_water());
    }
}
