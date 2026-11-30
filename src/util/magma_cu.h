// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ernir Erlingsson

#ifndef LAZYDBC_MAGMA_CU_H
#define LAZYDBC_MAGMA_CU_H

#ifndef LAZYDBC_MAGMA_CONFIG_H
#error "Include magma_config.h, which picks the backend, instead of magma_cu.h"
#endif

#include <atomic>
#include <cassert>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <cuda_runtime.h>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/unique.h>

namespace par {
    namespace detail {
        template <typename T, typename I>
        struct gather_coordinate {
            T const *p_coordinates;
            I const *p_sorted_ids;
            T *p_reordered;
            std::size_t n_dimensions;
            __host__ __device__ void operator()(std::size_t const k) const noexcept {
                p_reordered[k] = p_coordinates[p_sorted_ids[k / n_dimensions] * n_dimensions + k % n_dimensions];
            }
        };

        template <typename T>
        using cuda_atomic_t = std::conditional_t<sizeof(T) == 4,
                std::conditional_t<std::is_signed_v<T>, int, unsigned int>,
                std::conditional_t<std::is_signed_v<T>, long long, unsigned long long>>;

        __device__ inline unsigned int to_bits(float const x) noexcept { return __float_as_uint(x); }
        __device__ inline unsigned long long to_bits(double const x) noexcept {
            return static_cast<unsigned long long>(__double_as_longlong(x));
        }
        __device__ inline float from_bits(unsigned int const bits) noexcept { return __uint_as_float(bits); }
        __device__ inline double from_bits(unsigned long long const bits) noexcept {
            return __longlong_as_double(static_cast<long long>(bits));
        }

        template <typename T>
        __device__ void atomic_min_max_cas(T *const address, T const val, bool const is_min) noexcept {
            auto *const p_bits = reinterpret_cast<decltype(to_bits(val)) *>(address);
            auto old = *p_bits;
            while (is_min ? val < from_bits(old) : from_bits(old) < val) {
                auto const assumed = old;
                old = atomicCAS(p_bits, assumed, to_bits(val));
                if (old == assumed) {
                    break;
                }
            }
        }

        __device__ inline double atomic_add_cas(double *const address, double const val) noexcept {
            auto *const p_bits = reinterpret_cast<unsigned long long *>(address);
            unsigned long long old = *p_bits, assumed;
            do {
                assumed = old;
                old = atomicCAS(p_bits, assumed, to_bits(from_bits(assumed) + val));
            } while (old != assumed);
            return from_bits(old);
        }
    }

    template <typename T>
        requires std::is_arithmetic_v<T>
    void fill(d_vec<T> &v, std::size_t const begin, std::size_t const end, T const val) noexcept {
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
        thrust::fill(v.begin() + begin, v.begin() + end, val);
    }

    template <typename T, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void iota(d_vec<T> &v, std::size_t const begin, std::size_t const end, std::size_t const startval) noexcept {
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
        thrust::sequence(v.begin() + begin, v.begin() + end, startval);
    }

    template <typename T, typename S>
        requires detail::sum_of<S, T>
    S reduce(d_vec<T> const &v, std::size_t const begin, std::size_t const end, S const startval) noexcept {
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
        return thrust::reduce(v.begin() + begin, v.begin() + end, startval);
    }

    template <typename T, typename F,
              typename std::enable_if<std::is_arithmetic<T>::value || std::is_enum<T>::value>::type* = nullptr>
    std::size_t count_if(d_vec<T> const &v, std::size_t const begin, std::size_t const end, F const &functor) noexcept {
        detail::check_functor<F>();
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
        return static_cast<std::size_t>(thrust::count_if(v.begin() + begin, v.begin() + end, functor));
    }

    template <typename T, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void exclusive_scan(d_vec<T> const &v_input, std::size_t const in_begin, std::size_t const in_end,
            d_vec<T> &v_output, std::size_t const out_begin, T const init) noexcept {
#ifdef DEBUG_ON
        assert(in_begin <= in_end);
        assert(in_end <= v_input.size());
        assert(out_begin + (in_end - in_begin) <= v_output.size());
#endif
        thrust::exclusive_scan(v_input.begin() + in_begin, v_input.begin() + in_end, v_output.begin() + out_begin, init);
    }

    template <typename T, typename F, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void copy_if(d_vec<T> const &v_input, std::size_t const in_begin, std::size_t const in_end, d_vec<T> &v_output,
            std::size_t const out_begin, F const &functor) noexcept {
        detail::check_functor<F>();
#ifdef DEBUG_ON
        assert(in_begin <= in_end);
        assert(in_end <= v_input.size());
        assert(out_begin + (in_end - in_begin) <= v_output.size());
#endif
        auto it = thrust::copy_if(v_input.begin() + in_begin, v_input.begin() + in_end, v_output.begin() + out_begin,
                functor);
        v_output.resize(it - v_output.begin());
    }

    template <typename T>
        requires std::is_arithmetic_v<T>
    void unique(d_vec<T> &v, std::size_t const begin, std::size_t const end) noexcept {
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
        v.resize(thrust::unique(v.begin() + begin, v.begin() + end) - v.begin());
    }

    template <typename F>
    void for_each(std::size_t const begin, std::size_t const end, F const &functor) noexcept {
        detail::check_functor<F>();
#ifdef DEBUG_ON
        assert(begin <= end);
#endif
        thrust::for_each(thrust::device, thrust::counting_iterator<std::size_t>(begin),
                thrust::counting_iterator<std::size_t>(end), functor);
    }

    template <typename T, typename I, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void lower_bound(d_vec<T> const &v_input, std::size_t const in_begin, std::size_t const in_end,
            d_vec<T> const &v_value, std::size_t const value_begin, std::size_t const value_end,
            d_vec<I> &v_output, std::size_t const out_begin) noexcept {
#ifdef DEBUG_ON
        assert(in_begin <= in_end);
        assert(value_begin <= value_end);
        assert(in_end <= v_input.size());
        assert(value_end <= v_value.size());
        assert(out_begin + (value_end - value_begin) <= v_output.size());
#endif
        thrust::lower_bound(v_input.begin() + in_begin, v_input.begin() + in_end, v_value.begin() + value_begin,
                v_value.begin() + value_end, v_output.begin() + out_begin);
    }

    template <typename T, typename F, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void sort(d_vec<T> &v, std::size_t const begin, std::size_t const end, F const &functor) noexcept {
        detail::check_functor<F>();
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v.size());
#endif
        thrust::sort(v.begin() + begin, v.begin() + end, functor);
    }

    template <typename K, typename V>
        requires std::is_arithmetic_v<K> && std::is_arithmetic_v<V>
    void sort_by_key(d_vec<K> &v_key, d_vec<V> &v_value, std::size_t const begin, std::size_t const end) noexcept {
#ifdef DEBUG_ON
        assert(begin <= end);
        assert(end <= v_key.size());
        assert(end <= v_value.size());
#endif
        thrust::stable_sort_by_key(v_key.begin() + begin, v_key.begin() + end, v_value.begin() + begin);
    }

    template <typename T1, typename T2, typename F, typename std::enable_if<std::is_arithmetic<T1>::value>::type* = nullptr>
    void transform(d_vec<T1> const &v_input, std::size_t const in_begin, std::size_t const in_end, d_vec<T2> &v_output,
            std::size_t const out_begin, F const &functor) noexcept {
        detail::check_functor<F>();
#ifdef DEBUG_ON
        assert(in_begin <= in_end);
        assert(in_end <= v_input.size());
        assert(out_begin + (in_end - in_begin) <= v_output.size());
#endif
        thrust::transform(v_input.begin() + in_begin, v_input.begin() + in_end, v_output.begin() + out_begin, functor);
    }

    template <typename T>
        requires detail::atomic_number<T>
    __host__ __device__ void atomic_min(T *const address, T const val) noexcept {
#ifdef __CUDA_ARCH__
        if constexpr (std::is_integral_v<T>) {
            using U = detail::cuda_atomic_t<T>;
            atomicMin(reinterpret_cast<U *>(address), static_cast<U>(val));
        } else {
            detail::atomic_min_max_cas(address, val, true);
        }
#else
        std::atomic_ref<T> ref(*address);
        T current = ref.load();
        while (val < current && !ref.compare_exchange_weak(current, val)) {
        }
#endif
    }

    template <typename T>
        requires detail::atomic_number<T>
    __host__ __device__ void atomic_max(T *const address, T const val) noexcept {
#ifdef __CUDA_ARCH__
        if constexpr (std::is_integral_v<T>) {
            using U = detail::cuda_atomic_t<T>;
            atomicMax(reinterpret_cast<U *>(address), static_cast<U>(val));
        } else {
            detail::atomic_min_max_cas(address, val, false);
        }
#else
        std::atomic_ref<T> ref(*address);
        T current = ref.load();
        while (current < val && !ref.compare_exchange_weak(current, val)) {
        }
#endif
    }

    template <typename T>
        requires detail::atomic_number<T>
    __host__ __device__ T atomic_add(T *const address, T const val) noexcept {
#ifdef __CUDA_ARCH__
        if constexpr (std::is_integral_v<T>) {
            using U = std::make_unsigned_t<detail::cuda_atomic_t<T>>;
            return static_cast<T>(atomicAdd(reinterpret_cast<U *>(address), static_cast<U>(val)));
        } else if constexpr (std::is_same_v<T, double> && __CUDA_ARCH__ < 600) {
            return detail::atomic_add_cas(address, val);
        } else {
            return atomicAdd(address, val);
        }
#else
        return std::atomic_ref<T>(*address).fetch_add(val);
#endif
    }

    template <typename T, typename std::enable_if<std::is_arithmetic<T>::value>::type* = nullptr>
    void copy(d_vec<T> const &v_input, std::size_t const in_begin, std::size_t const in_end, d_vec<T> &v_output,
            std::size_t const out_begin) {
#ifdef DEBUG_ON
        assert(in_begin <= in_end);
        assert(in_end <= v_input.size());
        assert(out_begin + (in_end - in_begin) <= v_output.size());
#endif
        thrust::copy(v_input.begin() + in_begin, v_input.begin() + in_end, v_output.begin() + out_begin);
    }

    inline void copy_bytes(void const *const p_from, void *const p_to, std::size_t const n) noexcept {
        thrust::copy_n(thrust::device, static_cast<unsigned char const *>(p_from), n,
                static_cast<unsigned char *>(p_to));
    }

    template <typename T, typename I>
        requires std::is_arithmetic_v<T> && std::is_integral_v<I>
    void reorder_coordinates(d_vec<T> &coordinates, d_vec<I> const &sorted_ids, std::size_t n_dimensions) {
#ifdef DEBUG_ON
        assert(sorted_ids.size() * n_dimensions == coordinates.size());
#endif
        d_vec<T> reordered_coordinates(coordinates.size());
        for_each(0, coordinates.size(), detail::gather_coordinate<T, I>{raw_ptr(coordinates), raw_ptr(sorted_ids),
                raw_ptr(reordered_coordinates), n_dimensions});
        coordinates.swap(reordered_coordinates);
    }

    inline std::size_t floats_per_ms() noexcept {
        int device = 0, clock_khz = 0, bus_bits = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device);
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device);
        return static_cast<std::size_t>(clock_khz) * static_cast<std::size_t>(bus_bits) / 16;
    }

    inline std::size_t concurrency() noexcept {
        int device = 0, n_sm = 0, threads_per_sm = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, device);
        cudaDeviceGetAttribute(&threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device);
        return static_cast<std::size_t>(n_sm) * static_cast<std::size_t>(threads_per_sm);
    }

    inline int memory_id() noexcept {
        int device = 0, domain = 0, bus = 0, slot = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&domain, cudaDevAttrPciDomainId, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&bus, cudaDevAttrPciBusId, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&slot, cudaDevAttrPciDeviceId, device) != cudaSuccess) {
            return 0;
        }
        return (domain << 16 | bus << 8 | slot) & 0x7fffffff;
    }

    inline std::size_t free_bytes(int const n_rank) noexcept {
        std::size_t free = 0, total = 0;
        return cudaMemGetInfo(&free, &total) == cudaSuccess ? free / static_cast<std::size_t>(n_rank) : 0;
    }

    inline bool use_device(int const local_rank) noexcept {
        int n_device = 0;
        if (cudaGetDeviceCount(&n_device) != cudaSuccess || n_device == 0) {
            return false;
        }
        return cudaSetDevice(local_rank % n_device) == cudaSuccess;
    }
}

#endif
