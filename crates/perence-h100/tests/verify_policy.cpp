#include "../kernels/h20_verify.cuh"
#include <cstdio>
int main() {
    for(int sms : {78,132}) for(bool official : {false,true}) {
        for(int v : {130101,130102,120900}) for(const char *flag : {(const char*)nullptr,"1","0"}) {
            bool want=sms==78 && official && (!flag || flag[0]=='1');
            auto cfg=hopper::H20Verify::select(flag,sms,official,v);
            if(cfg.enabled!=want || cfg.split!=(want && v==130101)) return 1;
        }
    }
    for(const char *bad : {"","-1","sure","10"}) {
        try { hopper::H20Verify::select(bad,78,true,130101);return 2; }
        catch(const std::invalid_argument &) {}
    }
    std::puts("PASS H20 official-only dispatch, cuBLAS guard and environment override");
}
