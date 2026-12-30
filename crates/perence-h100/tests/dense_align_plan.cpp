#include "../kernels/dense_prefix.cuh"
#include <cassert>
#include <cstdio>

int main() {
    static_assert(hopper::prefix_rows(2052)==1760);
    static_assert(hopper::prefix_rows(2377)==1776);
    static_assert(hopper::prefix_rows(2587)==1984);
    static_assert(hopper::prefix_rows(4032)==1872);
    static_assert(hopper::prefix_rows(4096)==1936);
    for(int n=2052;n<=8192;n++) {
        int p=hopper::prefix_rows(n);
        assert(p>=1744 && p<=2048 && p%16==0);
        int rem=(n-p)%312;
        assert(rem>=281 && rem<=296);
    }
    std::puts("PASS dense prefix cut, 6141 valid lengths and suffix occupancy");
}
