#include "../kernels/final_attention.cuh"
#include <cassert>
#include <cstdio>

int main() {
    using hopper::final_queries;
    for(int m=1;m<=8192;m++) {
        for(int stride:{512,1024,16384}) {
            assert(final_queries(m,stride,0)==m);
            assert(final_queries(m,stride,m)==0);
            if(m<=8) continue;
            int n=final_queries(m,stride,m-1);
            if(stride<=512 && m>1024) {
                assert((m-n)%4==0 && n>=1 && n<=4);
            } else if(stride<=512 && m>96) assert(n==1);
            else if(stride>512 && m>240) assert(n==1);
            else assert(n==m);
        }
    }
    std::puts("PASS final queries, dense tiles and split-reduction exclusions");
}
