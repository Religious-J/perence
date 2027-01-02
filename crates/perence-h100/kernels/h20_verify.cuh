#pragma once
#include <cstring>
#include <stdexcept>

namespace hopper {
// len is in [2,4], count in [1,len]. Both affect the captured kernels.
inline constexpr unsigned commit_key(int len,int count) {
    return len*8+count;
}

struct H20Verify {
    bool enabled=false,split=false,row=false;
    static constexpr bool batch_rows(int m) { return m>4 && m<=32; }
    static constexpr bool wide_rows(int m) { return m>32 && m<=256; }
    bool wide_projection(int batch,int len,int tail,int groups,bool verify) const {
        return split && !tail && !groups && wide_rows(batch*len) &&
               (verify ? len>=2 && len<=4 : len==1);
    }
    bool batch_projection(int m,int n,int k) const {
        return enabled && batch_rows(m) && k==2048 &&
               (n==12288 || n==9216 || n==248320);
    }
    bool map_exchange(bool graphs,bool draft,bool bf_head) const {
        return graphs && (enabled || row || (!draft && bf_head));
    }
    bool commit_prefix(int batch,int len,int tail,bool verify) const {
        return (enabled || row) && verify && batch==1 && !tail && len>=2 && len<=4;
    }
    bool row_gdn(int m,int batch,int tail,int groups,bool verify,bool sparse,bool bf_out) const {
        return row && !sparse && batch==1 && !tail && !groups &&
               (verify?m==4:(m==1 && !bf_out));
    }
    bool row_gate(int m,bool linked) const {
        // The 1024-thread E4M3 pack can hide sigmoid latency for one
        // token. Four such CTAs contend with the recurrent state update.
        return row && m==1 && linked;
    }
    bool link_mix(int rows,bool injection) const {
        return injection && ((row && rows==4) || ((enabled || row) && rows==1));
    }
    bool packed_rows(int rows,bool sparse,int stride) const {
        return rows>=2 && rows<=4 && (!sparse || stride<=512 || enabled);
    }
    int packed_attention(int count,int groups,int width) const {
        // width is the longest span. Only equality certifies that all spans
        // have identical lengths. Nonuniform packs retain per-row KV loads.
        return (enabled || row) && count>1024 && groups>=2 && groups*width==count ? width : 1;
    }
    int prompt_span(int n,int tail,int groups,int width) const {
        // n is the verifier prefix. Its expanded QKV uses the 4096*m
        // float gate workspace. Prompt tiles never cross a slot boundary.
        if(!split || tail<=0 || n>512 || tail>4096 || n+tail<=1024 || 2*n>tail) return 0;
        if(tail>2048 && (groups<3 || groups>4 || width<=512 || width>1024))return 0;
        if(!groups) return n && !(tail%16) ? tail : 0;
        return groups>=2 && groups*width==tail && !(width%16) ? width : 0;
    }
    bool pack_prompt(int batch,int len,int tail,int groups,bool verify) const {
        // Only these dimensions were validated for BF16 GEMM output and
        // complete 16-row GDN tiles. Other spans keep the materialized path.
        return split && !verify && batch==1 && !tail && !groups && len>=256 && len<=1024 && !(len%16);
    }
    static H20Verify select(const char *flag,int sms,bool official,int version,bool row_weights=false) {
        if(flag && std::strcmp(flag,"0") && std::strcmp(flag,"1"))
            throw std::invalid_argument("PERENCE_H20_VERIFY must be 0 or 1");
        // Device::init already checks the exact GPU name and SM count.
        bool h20=sms==78 && (!flag || *flag=='1');
        bool use=h20 && official;
        // The default GEMM reduction tree can vary by cuBLAS release.
        // Only split the 4096-wide GEMM on a validated implementation.
        return {use,use && version==130101,h20 && !official && row_weights};
    }
};
}
