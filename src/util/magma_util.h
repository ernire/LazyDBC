// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ernir Erlingsson

#ifndef LAZYDBC_MAGMA_UTIL_H
#define LAZYDBC_MAGMA_UTIL_H

#include <algorithm>
#include <string>
#include <type_traits>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace magma_util {
    template<class T, typename std::enable_if<std::is_integral<T>::value>::type* = nullptr>
    T get_block_size(T block_index, T number_of_samples, T number_of_blocks) noexcept {
        T block = (number_of_samples / number_of_blocks);
        T reserve = number_of_samples % number_of_blocks;
        if (reserve > 0 && block_index < reserve) {
            return block + 1;
        }
        return block;
    }

    template<class T, typename std::enable_if<std::is_integral<T>::value>::type* = nullptr>
    T get_block_offset(T block_index, T number_of_samples, T number_of_blocks) noexcept {
        T block = (number_of_samples / number_of_blocks);
        T reserve = number_of_samples % number_of_blocks;
        return block_index * block + std::min(block_index, reserve);
    }

    template<class V>
    std::string read_input_bin(std::string const &path, V &v_coord, std::size_t &n_total, std::size_t &n_dim,
            std::size_t const block_index, std::size_t const number_of_blocks) {
        static_assert(std::is_same_v<typename V::value_type, float>, "magma bin files hold float32 values");
        static_assert(std::endian::native == std::endian::little, "reading magma bin files needs a little-endian host");
        std::ifstream file(path, std::ios::binary);
        std::int32_t header[2] = {0, 0};
        file.read(reinterpret_cast<char *>(header), sizeof(header));
        std::error_code size_error;
        auto const file_size = std::filesystem::file_size(path, size_error);
        if (!file.is_open() || size_error) {
            return path + ": cannot be read";
        }
        if (!file || header[0] <= 0 || header[1] <= 0) {
            return path + ": not a magma bin file (bad header)";
        }
        if (file_size != sizeof(header) + static_cast<std::size_t>(header[0]) * header[1] * sizeof(float)) {
            return path + ": not a magma bin file (the size does not match the header's "
                    + std::to_string(header[0]) + " x " + std::to_string(header[1]) + " values)";
        }
        n_total = header[0];
        n_dim = header[1];
        v_coord.resize(get_block_size(block_index, n_total, number_of_blocks) * n_dim);
        if (!v_coord.empty()) {
            file.seekg(sizeof(header) + get_block_offset(block_index, n_total, number_of_blocks) * n_dim * sizeof(float));
            file.read(reinterpret_cast<char *>(v_coord.data()), v_coord.size() * sizeof(float));
        }
        return file ? "" : path + ": read failed";
    }

}

#endif
