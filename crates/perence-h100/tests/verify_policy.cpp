#include "../kernels/h20_verify.cuh"
#include <cstdio>
#include <initializer_list>
int main() {
    for(int sms : {78,132}) for(bool official : {false,true}) {
        for(int v : {130101,130102,120900}) for(const char *flag : {(const char*)nullptr,"1","0"}) {
            bool want=sms==78 && official && (!flag || flag[0]=='1');
            auto cfg=hopper::H20Verify::select(flag,sms,official,v);
            if(cfg.enabled!=want || cfg.split!=(want && v==130101)) return 1;
            for(int m:{1,2,3,4,5,8}) for(int stride:{128,512,1024,4096,262144}) {
                bool active=m>=2 && m<=4;
                if(cfg.packed_rows(m,false,stride)!=active ||
                   cfg.packed_rows(m,true,stride)!=(active && (want || stride<=512)))return 4;
            }
            for(int n:{128,239,255,256,272,511,512,1008,1024,1040,2048}) {
                bool ok=want && v==130101 && n>=256 && n<=1024 && !(n%16);
                if(cfg.pack_prompt(1,n,0,0,false)!=ok || cfg.pack_prompt(2,n,0,0,false) ||
                   cfg.pack_prompt(1,n,1,0,false) || cfg.pack_prompt(1,n,0,1,false) ||
                   cfg.pack_prompt(1,n,0,0,true))return 3;
            }
        }
    }
    for(const char *bad : {"","-1","sure","10"}) {
        try { hopper::H20Verify::select(bad,78,true,130101);return 2; }
        catch(const std::invalid_argument &) {}
    }
    std::puts("PASS H20 official-only dispatch, cuBLAS guard and environment override");
}
