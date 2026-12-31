#pragma once
#include <cstring>
#include <stdexcept>

namespace hopper {
struct H20Verify {
    bool enabled=false,split=false;
    static H20Verify select(const char *flag,int sms,bool official,int version) {
        if(flag && std::strcmp(flag,"0") && std::strcmp(flag,"1"))
            throw std::invalid_argument("PERENCE_H20_VERIFY must be 0 or 1");
        // Device::init already checks the exact GPU name and SM count.
        bool use=sms==78 && official && (!flag || *flag=='1');
        // The default GEMM reduction tree can vary by cuBLAS release.
        // Only split the 4096-wide GEMM on a validated implementation.
        return {use,use && version==130101};
    }
};
}
