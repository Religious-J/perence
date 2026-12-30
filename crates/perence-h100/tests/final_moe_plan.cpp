#include "../kernels/final_moe.cuh"
#include <cstdio>

int main() {
    using hopper::first_expert_row;
    static_assert(first_expert_row(39,1,128,0,1,5)==127);
    static_assert(first_expert_row(39,1,1024,0,1,7)==1023);
    static_assert(first_expert_row(39,1,8192,0,0,0)==8192);
    static_assert(first_expert_row(39,1,2048,0,0,4)==2048);
    static_assert(first_expert_row(39,1,2048,0,0,16)==2047);
    static_assert(first_expert_row(39,1,2048,0,1,23)==2047);
    for(int i=0;i<40;i++) {
        for(int n=1;n<=8192;n++) {
            if(i!=39 && first_expert_row(i,1,n,0,1,7)!=0) return 1;
            if(first_expert_row(i,1,n,0,n,2)!=0) return 2;
            if(first_expert_row(i,1,4,n,5,8+64+2)!=0) return 3;
            if(first_expert_row(i,0,1,n,2,128+64+2)!=0) return 4;
            if(first_expert_row(i,8,n,0,0,4)!=0) return 5;
            if(first_expert_row(i,1,n,0,1,7)!=(i==39 && n>8 ? n-1 : 0)) return 6;
        }
        for(int n=1;n<=8;n++) {
            if(first_expert_row(i,1,n,0,n,8+2)!=0) return 7;
            if(first_expert_row(i,1,n,0,1,1)!=0) return 8;
        }
    }
    std::puts("PASS final expert routing, cache save, intermediate chunks, packed and speculative exclusions");
}
