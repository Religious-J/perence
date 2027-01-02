#include "../kernels/h20_verify.cuh"
#include <cstdio>
#include <initializer_list>
int main() {
    for(int sms : {78,132}) for(bool official : {false,true}) {
        for(int v : {130101,130102,120900}) for(const char *flag : {(const char*)nullptr,"1","0"}) {
            bool want=sms==78 && official && (!flag || flag[0]=='1');
            auto cfg=hopper::H20Verify::select(flag,sms,official,v);
            if(cfg.enabled!=want || cfg.split!=(want && v==130101) || cfg.row) return 1;
            for(int batch:{1,2,8,9,11,16,32,33,64})for(int len:{1,2,3,4,5,8}) {
                int m=batch*len;
                bool large=m>32 && m<=256;
                if(hopper::H20Verify::wide_rows(m)!=large)return 20;
                for(bool verify:{true,false}) {
                    bool ok=large && want && v==130101 && (verify?(len>=2 && len<=4):len==1);
                    if(cfg.wide_projection(batch,len,0,0,verify)!=ok ||
                       cfg.wide_projection(batch,len,1,0,verify) ||
                       cfg.wide_projection(batch,len,0,2,verify))return 21;
                }
            }
            auto row=hopper::H20Verify::select(flag,sms,official,v,true);
            bool per_row=sms==78 && !official && (!flag || flag[0]=='1');
            if(row.row!=per_row || row.enabled!=want || row.split!=cfg.split) return 5;
            for(bool graphs:{false,true})for(bool spec:{false,true}) {
                bool mapped=graphs && (per_row || want || (!spec && official));
                if(row.map_exchange(graphs,spec,official)!=mapped) return 10;
            }
            for(int m:{1,2,3,4,5,8})for(bool verify:{false,true}) {
                bool on=per_row && (verify?m==4:m==1);
                if(row.row_gdn(m,1,0,0,verify,false,false)!=on ||
                   row.row_gdn(m,2,0,0,verify,false,false) ||
                   row.row_gdn(m,1,1,0,verify,false,false) ||
                   row.row_gdn(m,1,0,1,verify,false,false) ||
                   row.row_gdn(m,1,0,0,verify,true,false) ||
                   row.row_gdn(m,1,0,0,verify,false,true)!=(on && verify))return 12;
                if(row.row_gate(m,on)!=(on && m==1) || row.row_gate(m,false))return 13;
            }
            for(int count:{1,2,3,4,5,8}) {
                if(row.commit_prefix(1,count,0,true)!=((want || per_row) && count>=2 && count<=4) ||
                   row.commit_prefix(2,count,0,true) || row.commit_prefix(1,count,1,true) ||
                   row.commit_prefix(1,count,0,false))return 11;
            }
            if(per_row && row.pack_prompt(1,1024,0,0,false)) return 6;
            for(int k:{1,2,3,4,5,8,32,256}) for(bool inject:{true,false})
                if(row.link_mix(k,inject)!=(inject && ((per_row && k==4) || ((want || per_row) && k==1))))
                    return 7;
            for(int m:{1,2,3,4,5,8}) for(int stride:{128,512,1024,4096,262144}) {
                bool active=m>=2 && m<=4;
                if(cfg.packed_rows(m,false,stride)!=active ||
                   cfg.packed_rows(m,true,stride)!=(active && (want || stride<=512)))return 4;
            }
            for(auto model:{cfg,row}) {
                bool on=want && v==130101;
                for(int prefix:{0,7,96,128,256,512}) for(int pack:{3,4}) {
                    if(model.prompt_span(prefix,pack*1024,pack,1024)!=(on?1024:0) ||
                       model.prompt_span(prefix,pack*768,pack,768)!=(on?768:0) ||
                       model.prompt_span(prefix,pack*1024-1,pack,1024) ||
                       model.prompt_span(prefix,pack*1023,pack,1023))return 22;
                }
                if(model.prompt_span(0,5120,5,1024) || model.prompt_span(0,3840,5,768) ||
                   model.prompt_span(4,3072,0,0) || model.prompt_span(513,4096,4,1024))return 23;
                if(model.prompt_span(0,2048,2,1024)!=(on?1024:0) ||
                   model.prompt_span(7,1024,0,0)!=(on?1024:0) ||
                   model.prompt_span(512,2048,4,512)!=(on?512:0))return 8;
                for(auto ignored:{model.prompt_span(0,1024,2,512),model.prompt_span(0,2047,2,1024),
                         model.prompt_span(0,2050,2,1025),model.prompt_span(0,2046,2,1023),
                         model.prompt_span(0,2304,2,1152),model.prompt_span(512,768,0,0),
                         model.prompt_span(128,0,0,0),model.prompt_span(0,2048,0,0),
                         model.prompt_span(513,2048,0,0)})
                    if(ignored)return 9;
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
    std::puts("PASS H20 separate official and row dispatch, cuBLAS guard and environment override");
}
