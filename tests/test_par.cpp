// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ernir Erlingsson

#undef NDEBUG
#define DEBUG_ON

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iterator>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "util/magma_config.h"
#ifdef OMP_ON
#include <omp.h>
#endif

namespace {
    int failures = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                                   \
        }                                                                                 \
    } while (0)

    template <typename T>
    d_vec<T> to_device(std::vector<T> const &v) {
        return d_vec<T>(v.begin(), v.end());
    }

    template <typename T>
    std::vector<T> to_host(d_vec<T> const &v) {
        h_vec<T> const h = v;
        return std::vector<T>(h.begin(), h.end());
    }

    std::vector<int> random_ints(std::size_t const n, int const mod, unsigned const seed) {
        std::mt19937 rng(seed);
        std::vector<int> v(n);
        for (auto &x : v) {
            x = static_cast<int>(rng() % static_cast<unsigned>(mod));
        }
        return v;
    }

    void test_fill_iota() {
        d_vec<int> v(10, 0);
        par::fill(v, 2, 7, 5);
        CHECK((to_host(v) == std::vector<int>{0, 0, 5, 5, 5, 5, 5, 0, 0, 0}));
        par::iota(v, 3, 8, 100);
        CHECK((to_host(v) == std::vector<int>{0, 0, 5, 100, 101, 102, 103, 104, 0, 0}));
    }

    void test_reduce_count_if() {
        std::size_t const n = 100000;
        d_vec<long> v(n);
        par::iota(v, 0, n, 0);
        auto const h = to_host(v);
        long const expected_sum = std::accumulate(h.begin() + 10, h.end(), 7L);
        CHECK(par::reduce(v, 10, n, 7L) == expected_sum);
        auto const is_mult3 = [] MAGMA_FN (long const x) { return x % 3 == 0; };
        auto const expected_cnt = static_cast<std::size_t>(std::count_if(h.begin() + 10, h.end(), is_mult3));
        CHECK(par::count_if(v, 10, n, is_mult3) == expected_cnt);
    }

    void test_exclusive_scan() {
        d_vec<int> in(20, 1), out(25, -1);
        par::exclusive_scan(in, 5, 15, out, 3, 100);
        auto const h = to_host(out);
        for (std::size_t i = 0; i < h.size(); ++i) {
            bool const written = i >= 3 && i < 13;
            CHECK(h[i] == (written ? 100 + static_cast<int>(i - 3) : -1));
        }
    }

    void test_copy_if() {
        auto const is_mult3 = [] MAGMA_FN (int const x) { return x % 3 == 0; };
        d_vec<int> in(1003);
        par::iota(in, 0, in.size(), 0);
        auto const h_in = to_host(in);
        d_vec<int> out(1005, -1);
        par::copy_if(in, 3, 1003, out, 5, is_mult3);
        std::vector<int> expected(5, -1);
        std::copy_if(h_in.begin() + 3, h_in.end(), std::back_inserter(expected), is_mult3);
        CHECK(to_host(out) == expected);

        d_vec<int> large(100003);
        par::iota(large, 0, large.size(), 0);
        d_vec<int> all(large.size(), -1);
        par::copy_if(large, 0, large.size(), all, 0, [] MAGMA_FN (int) { return true; });
        CHECK(to_host(all) == to_host(large));

        d_vec<int> none(2 + in.size(), -1);
        par::copy_if(in, 0, in.size(), none, 2, [] MAGMA_FN (int) { return false; });
        CHECK(none.size() == 2);
        d_vec<int> few(10, -1);
        par::copy_if(in, 0, 5, few, 0, [] MAGMA_FN (int const x) { return x != 2; });
        CHECK((to_host(few) == std::vector<int>{0, 1, 3, 4}));
    }

    void test_unique() {
        auto v = to_device(std::vector<int>{1, 1, 2, 3, 3, 3, 7});
        par::unique(v, 0, v.size());
        CHECK((to_host(v) == std::vector<int>{1, 2, 3, 7}));
        auto sub = to_device(std::vector<int>{5, 5, 1, 1, 2, 2, 9});
        par::unique(sub, 2, 6);
        CHECK((to_host(sub) == std::vector<int>{5, 5, 1, 2}));
        d_vec<int> empty;
        par::unique(empty, 0, 0);
        CHECK(empty.empty());
        auto h = random_ints(100000, 1000, 5);
        std::sort(h.begin(), h.end());
        std::vector<std::uint64_t> keys(h.begin(), h.end());
        auto many = to_device(keys);
        par::unique(many, 0, many.size());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        CHECK(to_host(many) == keys);
    }

    void test_for_each_transform_copy() {
        d_vec<long> out(1000, 0);
        long *const p_out = raw_ptr(out);
        par::for_each(0, out.size(), [=] MAGMA_FN (std::size_t const i) { p_out[i] = 2 * static_cast<long>(i); });
        auto const h_out = to_host(out);
        for (std::size_t i = 0; i < h_out.size(); ++i) {
            CHECK(h_out[i] == 2 * static_cast<long>(i));
        }

        d_vec<int> in(100);
        par::iota(in, 0, in.size(), 0);
        int const *const p_in = raw_ptr(in);
        d_vec<int> reversed(in.size());
        int *const p_reversed = raw_ptr(reversed);
        std::size_t const n = in.size();
        par::for_each(0, n, [=] MAGMA_FN (std::size_t const i) { p_reversed[i] = p_in[n - 1 - i]; });
        auto const h_reversed = to_host(reversed);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(h_reversed[i] == static_cast<int>(n - 1 - i));
        }

        d_vec<long> squares(60, -1);
        par::transform(in, 10, 60, squares, 5, [] MAGMA_FN (int const x) { return static_cast<long>(x) * x; });
        auto const h_squares = to_host(squares);
        for (std::size_t i = 0; i < h_squares.size(); ++i) {
            long const x = static_cast<long>(i) + 5;
            CHECK(h_squares[i] == (i >= 5 && i < 55 ? x * x : -1));
        }

        d_vec<int> copied(30, -1);
        par::copy(in, 40, 60, copied, 5);
        auto const h_copied = to_host(copied);
        for (std::size_t i = 0; i < h_copied.size(); ++i) {
            CHECK(h_copied[i] == (i >= 5 && i < 25 ? static_cast<int>(i) + 35 : -1));
        }
    }

    void test_bounds() {
        auto const sorted = to_device(std::vector<int>{1, 3, 3, 5, 7, 9});
        auto const values = to_device(std::vector<int>{0, 3, 4, 10});

        d_vec<std::size_t> out(5, 99);
        par::lower_bound(sorted, 0, 6, values, 0, 4, out, 1);
        CHECK((to_host(out) == std::vector<std::size_t>{99, 0, 1, 3, 6}));
        d_vec<int> out_sub(4);
        par::lower_bound(sorted, 1, 6, values, 0, 4, out_sub, 0);
        CHECK((to_host(out_sub) == std::vector<int>{0, 0, 2, 5}));

        d_vec<std::size_t> empty_out;
        par::lower_bound(sorted, 0, 6, values, 2, 2, empty_out, 0);
        CHECK(empty_out.empty());
    }

    void test_sort() {
        for (std::size_t const n : {500, 50000, 1000003}) {
            for (int const mod : {1 << 30, 7}) {
                auto const h = random_ints(n, mod, 42);
                auto expected = h;
                std::sort(expected.begin(), expected.end());
                auto v = to_device(h);
                par::sort(v, 0, v.size(), std::less<int>{});
                CHECK(to_host(v) == expected);
            }
        }

        auto const h_desc = random_ints(300000, 1 << 30, 7);
        auto expected_desc = h_desc;
        std::sort(expected_desc.begin(), expected_desc.end(), std::greater<int>{});
        auto desc = to_device(h_desc);
        par::sort(desc, 0, desc.size(), std::greater<int>{});
        CHECK(to_host(desc) == expected_desc);

        auto const h_sub = random_ints(300000, 1000, 1);
        auto expected_sub = h_sub;
        std::sort(expected_sub.begin() + 1000, expected_sub.begin() + 250000);
        auto sub = to_device(h_sub);
        par::sort(sub, 1000, 250000, std::less<int>{});
        CHECK(to_host(sub) == expected_sub);
    }

    std::vector<std::uint32_t> stable_order(std::vector<float> const& keys, std::size_t const begin, std::size_t const end) {
        std::vector<std::uint32_t> order(keys.size());
        std::iota(order.begin(), order.end(), std::uint32_t{0});
        std::stable_sort(order.begin() + begin, order.begin() + end,
                [&keys](std::uint32_t const a, std::uint32_t const b) { return keys[a] < keys[b]; });
        return order;
    }

    void check_sort_by_key(std::vector<float> const& h_keys, std::size_t const begin, std::size_t const end) {
        auto const order = stable_order(h_keys, begin, end);
        std::vector<float> expected_keys(h_keys.size());
        for (std::size_t i = 0; i < h_keys.size(); ++i) {
            expected_keys[i] = h_keys[order[i]];
        }
        auto keys = to_device(h_keys);
        d_vec<std::uint32_t> values(h_keys.size());
        par::iota(values, 0, values.size(), 0);
        par::sort_by_key(keys, values, begin, end);
        CHECK(to_host(keys) == expected_keys);
        CHECK(to_host(values) == order);
    }

    void test_sort_by_key() {
        auto keys = to_device(std::vector<float>{3, 1, 2, 1, 3});
        auto values = to_device(std::vector<std::uint32_t>{0, 1, 2, 3, 4});
        par::sort_by_key(keys, values, 0, keys.size());
        CHECK((to_host(keys) == std::vector<float>{1, 1, 2, 3, 3}));
        CHECK((to_host(values) == std::vector<std::uint32_t>{1, 3, 2, 0, 4}));

        for (std::size_t const n : {500, 1000003}) {
            for (int const mod : {1 << 20, 7}) {
                auto const ints = random_ints(n, mod, 42);
                check_sort_by_key(std::vector<float>(ints.begin(), ints.end()), 0, n);
            }
        }

        auto const ints = random_ints(300000, 1000, 1);
        std::vector<float> const h_sub(ints.begin(), ints.end());
        check_sort_by_key(h_sub, 1000, 250000);
        check_sort_by_key(h_sub, 7, 7);
    }

    void test_atomics() {
        d_vec<int> min(1, 1 << 30), max(1, -(1 << 30));
        d_vec<long> sum(1, 0), min_l(1, 0);
        d_vec<std::size_t> count(1, 0), max_ul(1, 0);
        d_vec<float> max_f(1, -1e30f);
        d_vec<double> min_d(1, 1e300), sum_d(1, 0.0);
        int *const p_min = raw_ptr(min), *const p_max = raw_ptr(max);
        long *const p_sum = raw_ptr(sum), *const p_min_l = raw_ptr(min_l);
        std::size_t *const p_count = raw_ptr(count), *const p_max_ul = raw_ptr(max_ul);
        float *const p_max_f = raw_ptr(max_f);
        double *const p_min_d = raw_ptr(min_d), *const p_sum_d = raw_ptr(sum_d);
        std::size_t const n = 100000;
        d_vec<int> taken(n, 0);
        int *const p_taken = raw_ptr(taken);
        par::for_each(0, n, [=] MAGMA_FN (std::size_t const k) {
            int const i = static_cast<int>(k);
            par::atomic_min(p_min, i - 500);
            par::atomic_max(p_max, i);
            par::atomic_add(p_sum, 1L);
            par::atomic_min(p_min_l, -3000000000L * i);
            p_taken[par::atomic_add(p_count, std::size_t{1})] += 1;
            par::atomic_max(p_max_ul, k << 33);
            par::atomic_max(p_max_f, 0.25f * static_cast<float>(i));
            par::atomic_min(p_min_d, 0.5 * i - 7.0);
            par::atomic_add(p_sum_d, 0.5);
        });
        CHECK(to_host(min)[0] == -500);
        CHECK(to_host(max)[0] == static_cast<int>(n) - 1);
        CHECK(to_host(sum)[0] == static_cast<long>(n));
        CHECK(to_host(min_l)[0] == -3000000000L * static_cast<long>(n - 1));
        CHECK(to_host(count)[0] == n);
        auto const h_taken = to_host(taken);
        CHECK(std::all_of(h_taken.begin(), h_taken.end(), [](int const x) { return x == 1; }));
        CHECK(to_host(max_ul)[0] == (n - 1) << 33);
        CHECK(to_host(max_f)[0] == 0.25f * static_cast<float>(n - 1));
        CHECK(to_host(min_d)[0] == -7.0);
        CHECK(to_host(sum_d)[0] == 0.5 * static_cast<double>(n));
    }

    void test_copy_bytes() {
        d_vec<float> from(1000), to(1000, -1.0f);
        par::iota(from, 0, from.size(), 0);
        par::copy_bytes(raw_ptr(from) + 10, raw_ptr(to) + 20, 500 * sizeof(float));
        auto const h = to_host(to);
        for (std::size_t i = 0; i < h.size(); ++i) {
            CHECK(h[i] == (i >= 20 && i < 520 ? static_cast<float>(i - 10) : -1.0f));
        }
        par::copy_bytes(raw_ptr(from), raw_ptr(to), 0);
    }

    void test_reorder_coordinates() {
        auto coordinates = to_device(std::vector<int>{0, 1, 10, 11, 20, 21});
        par::reorder_coordinates(coordinates, to_device(std::vector<std::size_t>{2, 0, 1}), 2);
        CHECK((to_host(coordinates) == std::vector<int>{20, 21, 0, 1, 10, 11}));

        std::size_t const n = 100000, n_dim = 3;
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::shuffle(order.begin(), order.end(), std::mt19937(5));
        std::vector<float> points(n * n_dim), expected(n * n_dim);
        for (std::size_t i = 0; i < points.size(); ++i) {
            points[i] = static_cast<float>(i);
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t d = 0; d < n_dim; ++d) {
                expected[i * n_dim + d] = points[order[i] * n_dim + d];
            }
        }
        auto many = to_device(points);
        par::reorder_coordinates(many, to_device(order), n_dim);
        CHECK(to_host(many) == expected);
    }

}

int main() {
    test_fill_iota();
    test_reduce_count_if();
    test_exclusive_scan();
    test_copy_if();
    test_unique();
    test_for_each_transform_copy();
    test_bounds();
    test_sort();
    test_sort_by_key();
    test_atomics();
    test_copy_bytes();
    test_reorder_coordinates();

#ifdef OMP_ON
    std::printf("%s: %d failed checks with %d OpenMP threads\n", failures == 0 ? "PASS" : "FAIL", failures,
            omp_get_max_threads());
#else
    std::printf("%s: %d failed checks on the GPU\n", failures == 0 ? "PASS" : "FAIL", failures);
#endif
    return failures == 0 ? 0 : 1;
}
