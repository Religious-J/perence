#include "../kernels/dense_prefix.cuh"
#include <cassert>
#include <cstdio>

int main() {
    using hopper::dense_prefix;
    constexpr auto one=uint64_t(1)<<63;
    for(int n=1;n<=8192;n++) {
        const int stride=n/4<=512?512:n/4<=1024?1024:2048;
        assert(dense_prefix(true,1,n,0,0,0,stride)==(n>=2052));
        assert(!dense_prefix(false,1,n,0,0,0,stride));
        assert(!dense_prefix(true,1,n,0,1,0,stride));
        assert(!dense_prefix(true,2,n,0,0,0,stride));
        assert(!dense_prefix(true,1,n,1,0,0,stride));
        assert(!dense_prefix(true,1,n,0,0,8,stride));
        assert(!dense_prefix(true,1,n,0,0,0,512));
        uint64_t key=(((uint64_t(1)*16384+n)*8192)*524288+stride)*256+10;
        assert(hopper::prefix_graph_key(key,false)==key);
        assert(hopper::prefix_graph_key(key,true)==(key|one));
        assert(hopper::prefix_graph_key(key,true)!=key);
    }
    std::puts("PASS dense-prefix eligibility and graph separation");
}
