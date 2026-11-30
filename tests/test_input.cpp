// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ernir Erlingsson

#include <mpi.h>
#ifdef HDF5_ON
#include <hdf5.h>
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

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

    void check_block(magmaMPI const &mpi, magmaData const &data, std::size_t n_total, std::size_t n_dim) {
        CHECK(data.n_total == n_total);
        CHECK(data.n_dim == n_dim);
        CHECK(data.offset == magma_util::get_block_offset<std::size_t>(mpi.rank, n_total, mpi.n_nodes));
        CHECK(data.n_coord == magma_util::get_block_size<std::size_t>(mpi.rank, n_total, mpi.n_nodes));
        CHECK(data.v_coord.size() == data.n_coord * n_dim);
        CHECK(mpi.allReduce(data.n_coord, magmaMPI::Op::sum) == n_total);
    }

    void test_against_bin(magmaMPI const &mpi, std::string const &path, char const *bin_path) {
        auto const data = mpi.load_data(path);
        std::ifstream bin(bin_path, std::ios::binary);
        std::int32_t header[2] = {0, 0};
        bin.read(reinterpret_cast<char *>(header), sizeof(header));
        CHECK(bin.good());
        check_block(mpi, data, header[0], header[1]);

        std::vector<float> expected(data.n_coord * data.n_dim);
        bin.seekg(sizeof(header) + data.offset * data.n_dim * sizeof(float));
        bin.read(reinterpret_cast<char *>(expected.data()), expected.size() * sizeof(float));
        CHECK(bin.good());
        h_vec<float> const coord = data.v_coord;
        CHECK(coord.size() == expected.size());
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < coord.size() && i < expected.size(); ++i) {
            mismatches += coord[i] != expected[i];
        }
        CHECK(mismatches == 0);
    }

    std::size_t const small_n_total = 3, small_n_dim = 2;

    template<typename W>
    void test_small(magmaMPI const &mpi, std::string const &extension, std::string const &dataset_name, W const &write) {
        std::string const path = "test_input_small_np" + std::to_string(mpi.n_nodes) + extension;
        if (mpi.rank == 0) {
            write(path);
        }
        MPI_Barrier(mpi.comm);

        auto const data = mpi.load_data(path, dataset_name);
        check_block(mpi, data, small_n_total, small_n_dim);
        h_vec<float> const coord = data.v_coord;
        for (std::size_t i = 0; i < coord.size(); ++i) {
            CHECK(coord[i] == static_cast<float>(data.offset * small_n_dim + i) + 0.5f);
        }
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0) {
            std::remove(path.c_str());
        }
    }

    void write_small_bin(std::string const &path) {
        std::int32_t const header[2] = {small_n_total, small_n_dim};
        float const values[small_n_total * small_n_dim] = {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f};
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<char const *>(header), sizeof(header));
        file.write(reinterpret_cast<char const *>(values), sizeof(values));
        CHECK(file.good());
    }

#ifdef HDF5_ON
    void write_small_hdf5(std::string const &path) {
        double const values[small_n_total * small_n_dim] = {0.5, 1.5, 2.5, 3.5, 4.5, 5.5};
        hsize_t const dims[2] = {small_n_total, small_n_dim};
        hid_t const file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        hid_t const space = H5Screate_simple(2, dims, nullptr);
        hid_t const dataset = H5Dcreate2(file, "points", H5T_IEEE_F64LE, space,
                H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        CHECK(H5Dwrite(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) >= 0);
        H5Dclose(dataset);
        H5Sclose(space);
        H5Fclose(file);
    }
#endif

}

int main(int argc, char **argv) {
    magmaMPI::init(&argc, &argv);
    auto const mpi = magmaMPI::build();
    world_rank = mpi.rank;
    if (argc != 3) {
        if (mpi.rank == 0) {
            std::fprintf(stderr, "usage: test_input <data.bin> <the same data.h5>\n");
        }
        magmaMPI::finalize();
        return 1;
    }

    test_against_bin(mpi, argv[1], argv[1]);
    test_small(mpi, ".bin", "", write_small_bin);
#ifdef HDF5_ON
    test_against_bin(mpi, argv[2], argv[1]);
    test_small(mpi, ".h5", "points", write_small_hdf5);
#endif

    int const total_failures = mpi.allReduce(failures, magmaMPI::Op::sum);
    if (mpi.rank == 0) {
        std::printf("%s: %d failed checks on %d ranks\n", total_failures == 0 ? "PASS" : "FAIL",
                total_failures, mpi.n_nodes);
    }
    magmaMPI::finalize();
    return total_failures == 0 ? 0 : 1;
}
