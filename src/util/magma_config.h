// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ernir Erlingsson

#ifndef LAZYDBC_MAGMA_CONFIG_H
#define LAZYDBC_MAGMA_CONFIG_H

#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(OMP_ON) && defined(CUDA_ON)
#error "Define only one backend: OMP_ON or CUDA_ON"
#elif defined(OMP_ON)
template <typename T>
using s_vec = std::vector<T>;
template <typename T>
using h_vec = std::vector<T>;
template <typename T>
using d_vec = std::vector<T>;

template <typename T>
T *raw_ptr(d_vec<T> &v) noexcept { return v.data(); }
template <typename T>
T const *raw_ptr(d_vec<T> const &v) noexcept { return v.data(); }

#define MAGMA_FN
#elif defined(CUDA_ON)
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
template <typename T>
using s_vec = std::vector<T>;
template <typename T>
using h_vec = thrust::host_vector<T>;
template <typename T>
using d_vec = thrust::device_vector<T>;

template <typename T>
T *raw_ptr(d_vec<T> &v) noexcept { return thrust::raw_pointer_cast(v.data()); }
template <typename T>
T const *raw_ptr(d_vec<T> const &v) noexcept { return thrust::raw_pointer_cast(v.data()); }

#define MAGMA_FN __host__ __device__
#else
#error "No backend selected: define OMP_ON or CUDA_ON (CMake sets one from MAGMA_BACKEND)"
#endif

namespace par::detail {
    template <typename F>
    constexpr bool is_extended_lambda() noexcept {
#ifdef __CUDACC__
        return __nv_is_extended_device_lambda_closure_type(F) || __nv_is_extended_host_device_lambda_closure_type(F);
#else
        return false;
#endif
    }

    template <typename F>
    constexpr void check_functor() noexcept {
        static_assert(is_extended_lambda<F>() || std::is_trivially_copyable_v<F>,
                "par functors are copied to the GPU and must be trivially copyable: capture raw_ptr(v), not a d_vec v");
    }

    template <typename T>
    concept atomic_number = std::is_arithmetic_v<T> && (sizeof(T) == 4 || sizeof(T) == 8);

    template <typename S, typename T>
    concept sum_of = std::is_arithmetic_v<S> && std::is_arithmetic_v<T> &&
            (std::is_floating_point_v<S> || std::is_integral_v<T>) &&
            std::numeric_limits<S>::digits >= std::numeric_limits<T>::digits;
}

#ifdef OMP_ON
#include "magma_omp.h"
#else
#include "magma_cu.h"
#endif

#endif
