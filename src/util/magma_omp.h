// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ernir Erlingsson

#ifndef LAZYDBC_MAGMA_OMP_H
#define LAZYDBC_MAGMA_OMP_H

#ifndef LAZYDBC_MAGMA_CONFIG_H
#error "Include magma_config.h, which picks the backend, instead of magma_omp.h"
#endif

#include <vector>
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <omp.h>
#ifndef __GLIBCXX__
#error "The OMP backend needs libstdc++ (the GCC standard library) for par::sort"
#endif
#include <parallel/algorithm>
#include "magma_util.h"

namespace par {
    template <typename T>
        requires std::is_arithmetic_v<T>
    void fill(d_vec<T>& v, std::size_t begin, std::size_t end, T val) noexcept {
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
#pragma omp parallel for
        for (std::size_t i = begin; i < end; ++i) {
            v[i] = val;
        }
    }

    template <typename T, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void iota(d_vec<T>& v, std::size_t const begin, std::size_t const end,
              std::size_t const startval) noexcept {
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
#pragma omp parallel for
        for (std::size_t i = begin; i < end; ++i) {
            v[i] = startval + i - begin;
        }
    }

    template <typename T, typename S>
        requires detail::sum_of<S, T>
    S reduce(d_vec<T> const& v, std::size_t begin, std::size_t end, S startval) noexcept {
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
        S sum = startval;
#pragma omp parallel for reduction(+: sum)
        for (std::size_t i = begin; i < end; ++i) {
            sum += v[i];
        }
        return sum;
    }

    template <typename T, typename F,
              typename std::enable_if<std::is_arithmetic<T>::value || std::is_enum<T>::value>::type* = nullptr>
    std::size_t count_if(d_vec<T> const& v, std::size_t const begin, std::size_t const end,
                         F const& functor) noexcept {
        detail::check_functor<F>();
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
        std::size_t cnt = 0;
#pragma omp parallel for reduction(+:cnt)
        for (std::size_t i = begin; i < end; ++i) {
            if (functor(v[i]))
                ++cnt;
        }
        return cnt;
    }

    template <typename T, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void exclusive_scan(d_vec<T> const& v_input, std::size_t const in_begin, std::size_t const in_end,
                        d_vec<T>& v_output, std::size_t const out_begin, T const init) noexcept {
#ifdef DEBUG_ON
        assert(in_begin <= in_end);
        assert(in_end <= v_input.size());
        assert(out_begin + (in_end - in_begin) <= v_output.size());
#endif
        std::exclusive_scan(
            std::next(v_input.begin(), in_begin),
            std::next(v_input.begin(), in_end),
            std::next(v_output.begin(), out_begin),
            init);
    }

    template <typename T, typename F, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void copy_if(d_vec<T> const& v_input, std::size_t const in_begin, std::size_t const in_end,
                 d_vec<T>& v_output,
                 std::size_t const out_begin, F const& functor) noexcept {
        detail::check_functor<F>();
#ifdef DEBUG_ON
        assert(in_begin <= in_end);
        assert(in_end <= v_input.size());
        assert(out_begin + (in_end - in_begin) <= v_output.size());
#endif
        d_vec<std::size_t> v_t_val;
        std::size_t n_thread;
        #pragma omp parallel
        {
            #pragma omp single
            {
                n_thread = static_cast<std::size_t>(omp_get_num_threads());
                v_t_val.resize(n_thread * 2);
            }
            std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
            std::size_t size = magma_util::get_block_size(tid, in_end - in_begin, n_thread);
            std::size_t offset = magma_util::get_block_offset(tid, in_end - in_begin, n_thread);
            auto it_end = std::copy_if(std::next(v_input.begin(), offset + in_begin),
                                       std::next(v_input.begin(), offset + size + in_begin),
                                       std::next(v_output.begin(), offset + out_begin), functor);
            v_t_val[tid * 2] = offset + out_begin;
            v_t_val[tid * 2 + 1] = it_end - v_output.begin();
        }
        auto it_out = std::next(v_output.begin(), v_t_val[1]);
        for (std::size_t t = 1; t < n_thread; ++t) {
            auto const it_t_begin = std::next(v_output.begin(), v_t_val[t * 2]);
            auto const it_t_end = std::next(v_output.begin(), v_t_val[t * 2 + 1]);
            it_out = it_t_begin == it_out ? it_t_end : std::move(it_t_begin, it_t_end, it_out);
        }
        v_output.resize(std::distance(v_output.begin(), it_out));
    }

    template <typename T>
        requires std::is_arithmetic_v<T>
    void unique(d_vec<T>& v, std::size_t const begin, std::size_t const end) noexcept {
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
        v.resize(std::distance(v.begin(), std::unique(std::next(v.begin(), begin), std::next(v.begin(), end))));
    }

    template <typename F>
    void for_each(std::size_t const begin, std::size_t const end, F const& functor) noexcept {
        detail::check_functor<F>();
#ifdef DEBUG_ON
        assert(begin <= end);
#endif
#pragma omp parallel for
        for (std::size_t i = begin; i < end; ++i) {
            functor(i);
        }
    }

    template <typename T, typename I, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void lower_bound(d_vec<T> const& v_input, std::size_t const in_begin, std::size_t const in_end,
                     d_vec<T> const& v_value, std::size_t const value_begin, std::size_t const value_end,
                     d_vec<I>& v_output, std::size_t const out_begin) noexcept {
#ifdef DEBUG_ON
        assert(in_begin <= in_end);
        assert(value_begin <= value_end);
        assert(in_end <= v_input.size());
        assert(value_end <= v_value.size());
        assert(out_begin + (value_end - value_begin) <= v_output.size());
#endif
        auto it_input_begin = std::next(v_input.begin(), in_begin);
        auto it_input_end = std::next(v_input.begin(), in_end);
#pragma omp parallel for
        for (std::size_t i = 0; i < value_end - value_begin; ++i) {
            v_output[out_begin + i] = std::lower_bound(it_input_begin, it_input_end, v_value[i + value_begin])
                    - it_input_begin;
        }
    }

    template <typename T, typename F, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void sort(d_vec<T>& v, std::size_t const begin, std::size_t const end, F const& functor) noexcept {
        detail::check_functor<F>();
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
        __gnu_parallel::sort(std::next(v.begin(), begin), std::next(v.begin(), end), functor);
    }

    template <typename K, typename V>
        requires std::is_arithmetic_v<K> && std::is_arithmetic_v<V>
    void sort_by_key(d_vec<K>& v_key, d_vec<V>& v_value, std::size_t const begin, std::size_t const end) noexcept {
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v_key.size());
        assert(end <= v_value.size());
#endif
        struct key_value {
            K key;
            V value;
        };
        std::size_t const n = end - begin;
        auto const p_pair = std::make_unique_for_overwrite<key_value[]>(n);
#pragma omp parallel for
        for (std::size_t i = 0; i < n; ++i) {
            p_pair[i] = {v_key[begin + i], v_value[begin + i]};
        }
        __gnu_parallel::stable_sort(p_pair.get(), p_pair.get() + n,
                [](key_value const& a, key_value const& b) noexcept { return a.key < b.key; });
#pragma omp parallel for
        for (std::size_t i = 0; i < n; ++i) {
            v_key[begin + i] = p_pair[i].key;
            v_value[begin + i] = p_pair[i].value;
        }
    }

    template <typename T1, typename T2, typename F, typename std::enable_if<std::is_arithmetic<T1>::value>::type* =
                  nullptr>
    void transform(d_vec<T1> const& v_input, std::size_t const in_begin, std::size_t const in_end,
                   d_vec<T2>& v_output,
                   std::size_t const out_begin, F const& functor) noexcept {
        detail::check_functor<F>();
#ifdef DEBUG_ON
        assert(in_begin <= in_end);
        assert(in_end <= v_input.size());
        assert(out_begin + (in_end - in_begin) <= v_output.size());
#endif
#pragma omp parallel for
        for (std::size_t i = in_begin; i < in_end; ++i) {
            v_output[out_begin + i - in_begin] = functor(v_input[i]);
        }
    }

    template <typename T>
    requires detail::atomic_number<T>
    void atomic_min(T* address, T val) noexcept {
        T current;
#pragma omp atomic read
        current = *address;
        if (val < current) {
#pragma omp atomic compare
            *address = *address > val ? val : *address;
        }
    }

    template <typename T>
    requires detail::atomic_number<T>
    void atomic_max(T* address, T val) noexcept {
        T current;
#pragma omp atomic read
        current = *address;
        if (current < val) {
#pragma omp atomic compare
            *address = *address < val ? val : *address;
        }
    }

    template <typename T>
    requires detail::atomic_number<T>
    T atomic_add(T* address, T val) noexcept {
        T before;
#pragma omp atomic capture
        {
            before = *address;
            *address += val;
        }
        return before;
    }

    template <typename T, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void copy(d_vec<T> const& v_input, std::size_t const in_begin, std::size_t const in_end,
              d_vec<T>& v_output,
              std::size_t const out_begin) {
#ifdef DEBUG_ON
        assert(in_begin <= in_end);
        assert(in_end <= v_input.size());
        assert(out_begin + (in_end - in_begin) <= v_output.size());
#endif
        std::copy(std::next(v_input.begin(), in_begin), std::next(v_input.begin(), in_end),
                  std::next(v_output.begin(), out_begin));
    }

    inline void copy_bytes(void const* p_from, void* p_to, std::size_t const n) noexcept {
        std::memcpy(p_to, p_from, n);
    }

    template <typename T, typename I>
        requires std::is_arithmetic_v<T> && std::is_integral_v<I>
    void reorder_coordinates(d_vec<T>& coordinates, d_vec<I> const& sorted_ids, std::size_t n_dimensions) {
#ifdef DEBUG_ON
        assert(sorted_ids.size() * n_dimensions == coordinates.size());
#endif
        std::size_t n_points = sorted_ids.size();
        auto const p_reordered = std::make_unique_for_overwrite<T[]>(coordinates.size());

#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < n_points; ++i) {
            for (std::size_t j = 0; j < n_dimensions; ++j) {
                p_reordered[i * n_dimensions + j] = coordinates[sorted_ids[i] * n_dimensions + j];
            }
        }
#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < n_points; ++i) {
            for (std::size_t j = 0; j < n_dimensions; ++j) {
                coordinates[i * n_dimensions + j] = p_reordered[i * n_dimensions + j];
            }
        }
    }

    inline std::size_t floats_per_ms() noexcept {
        return static_cast<std::size_t>(omp_get_max_threads()) << 19;
    }

    inline std::size_t concurrency() noexcept {
        return static_cast<std::size_t>(omp_get_max_threads());
    }

    inline int memory_id() noexcept {
        return 0;
    }

    inline std::size_t free_bytes(int const n_rank) noexcept {
        std::ifstream file("/proc/meminfo");
        std::string key, rest;
        for (std::size_t kb = 0; file >> key >> kb; std::getline(file, rest)) {
            if (key == "MemAvailable:") {
                return (kb << 10) / static_cast<std::size_t>(n_rank);
            }
        }
        return 0;
    }

    inline bool use_device(int) noexcept {
        return true;
    }
}

#endif
