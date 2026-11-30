// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ernir Erlingsson

#include <mpi.h>

#include <cstddef>
#include <cstdio>

#include "util/magma_config.h"
#include "util/magma_mpi.h"
#include "util/magma_util.h"

namespace {
    int failures = 0;
    int world_rank = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[rank %d] %s:%d: CHECK(%s) failed\n", world_rank,       \
                    __FILE__, __LINE__, #cond);                                           \
            ++failures;                                                                   \
        }                                                                                 \
    } while (0)

    void test_blocks() {
        for (long n = 0; n <= 50; ++n) {
            for (long blocks = 1; blocks <= 9; ++blocks) {
                long expected_offset = 0;
                for (long i = 0; i < blocks; ++i) {
                    CHECK(magma_util::get_block_offset(i, n, blocks) == expected_offset);
                    expected_offset += magma_util::get_block_size(i, n, blocks);
                }
                CHECK(expected_offset == n);
            }
        }
    }

    template<typename T>
    void test_collectives(magmaMPI const &mpi) {
        int const n = mpi.n_nodes;
        int const r = mpi.rank;

        h_vec<T> h(3);
        for (int k = 0; k < 3; ++k) {
            h[k] = static_cast<T>((r + 1) * (k + 1));
        }
        d_vec<T> sum = h, max = h, min = h;
        mpi.allReduce(sum, magmaMPI::Op::sum);
        mpi.allReduce(max, magmaMPI::Op::max);
        mpi.allReduce(min, magmaMPI::Op::min);
        h_vec<T> const h_sum = sum, h_max = max, h_min = min;
        for (int k = 0; k < 3; ++k) {
            CHECK(h_sum[k] == static_cast<T>(n * (n + 1) / 2 * (k + 1)));
            CHECK(h_max[k] == static_cast<T>(n * (k + 1)));
            CHECK(h_min[k] == static_cast<T>(k + 1));
        }
        CHECK(mpi.allReduce(static_cast<T>(r), magmaMPI::Op::max) == static_cast<T>(n - 1));

        h_vec<T> hg(2 * n, static_cast<T>(0));
        for (int j = 0; j < 2; ++j) {
            hg[2 * r + j] = static_cast<T>(10 * r + j);
        }
        d_vec<T> g = hg;
        mpi.allGather(g);
        hg = g;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < 2; ++j) {
                CHECK(hg[2 * i + j] == static_cast<T>(10 * i + j));
            }
        }

        int const total = 2 * n + 1;
        s_vec<int> sizes(n), offsets(n);
        for (int i = 0; i < n; ++i) {
            sizes[i] = magma_util::get_block_size(i, total, n);
            offsets[i] = magma_util::get_block_offset(i, total, n);
        }
        h_vec<T> hv(total, static_cast<T>(0));
        for (int k = 0; k < sizes[r]; ++k) {
            hv[offsets[r] + k] = static_cast<T>(offsets[r] + k + 1);
        }
        d_vec<T> gv = hv;
        mpi.allGatherv(gv, sizes, offsets);
        hv = gv;
        for (int k = 0; k < total; ++k) {
            CHECK(hv[k] == static_cast<T>(k + 1));
        }
    }

    void test_type_precision(magmaMPI const &mpi) {
        int const n = mpi.n_nodes;
        d_vec<double> v(1, 1.0e10 + 0.5);
        mpi.allReduce(v, magmaMPI::Op::sum);
        h_vec<double> const h = v;
        CHECK(h[0] == n * (1.0e10 + 0.5));
        CHECK(mpi.allReduce(1L << 40, magmaMPI::Op::sum) == n * (1L << 40));
    }

}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    auto const mpi = magmaMPI::build();
    world_rank = mpi.rank;

    test_blocks();
    test_collectives<int>(mpi);
    test_collectives<unsigned int>(mpi);
    test_collectives<long>(mpi);
    test_collectives<unsigned long>(mpi);
    test_collectives<long long>(mpi);
    test_collectives<float>(mpi);
    test_collectives<double>(mpi);
    test_type_precision(mpi);

    int const total_failures = mpi.allReduce(failures, magmaMPI::Op::sum);
    if (mpi.rank == 0) {
        std::printf("%s: %d failed checks on %d ranks\n", total_failures == 0 ? "PASS" : "FAIL",
                total_failures, mpi.n_nodes);
    }
    MPI_Finalize();
    return total_failures == 0 ? 0 : 1;
}
