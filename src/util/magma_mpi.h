// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ernir Erlingsson

#ifndef LAZYDBC_MAGMA_MPI_H
#define LAZYDBC_MAGMA_MPI_H

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include "magma_config.h"
#include "magma_util.h"
#ifdef MPI_ON
#include <mpi.h>
#endif
#ifdef HDF5_ON
#include <hdf5.h>
#endif

struct magmaData {
    d_vec<float> v_coord;
    std::size_t n_total = 0, n_dim = 0, n_coord = 0, offset = 0;
};

template <typename T>
std::uint64_t magma_checksum(d_vec<T> const &v, std::size_t const begin, std::size_t const end) noexcept {
    static_assert(sizeof(T) <= sizeof(std::uint64_t), "magma_checksum takes values of at most 8 bytes");
    d_vec<std::uint64_t> v_mixed(end - begin);
    T const *const p_value = raw_ptr(v) + begin;
    std::uint64_t *const p_mixed = raw_ptr(v_mixed);
    par::for_each(0, end - begin, [=] MAGMA_FN (std::size_t const k) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, p_value + k, sizeof(T));
        p_mixed[k] = (bits + 1) * (2 * k + 1);
    });
    return par::reduce(v_mixed, 0, end - begin, std::uint64_t{0});
}

class magmaMPI {
public:
    enum class Op { max, min, sum };

private:
    inline static std::string input_file;

#if defined(CUDA_ON) || defined(STAGE_ON)
    static constexpr bool staged = true;
#else
    static constexpr bool staged = false;
#endif
    inline static d_vec<unsigned char> stage_send, stage_recv;

    template<typename T>
    static T *room(d_vec<unsigned char> &buffer, std::size_t const n) noexcept {
        std::size_t const bytes = n * sizeof(T);
        if (buffer.size() < bytes) {
            std::size_t const longer = std::max(bytes, 2 * buffer.size());
            buffer = d_vec<unsigned char>();
            buffer.resize(longer);
        }
        return reinterpret_cast<T *>(raw_ptr(buffer));
    }

    template<typename T>
    static T *to_stage(d_vec<T> &v) noexcept {
        if (!staged) {
            return raw_ptr(v);
        }
        T *const p_staged = room<T>(stage_recv, v.size());
        par::copy_bytes(raw_ptr(v), p_staged, v.size() * sizeof(T));
        return p_staged;
    }

    template<typename T>
    static void from_stage(T const *const p_staged, d_vec<T> &v) noexcept {
        if (staged) {
            par::copy_bytes(p_staged, raw_ptr(v), v.size() * sizeof(T));
        }
    }

#ifdef MPI_ON
    template<typename T>
    static MPI_Datatype mpi_type() noexcept {
        if constexpr (std::is_same_v<T, signed char>) return MPI_SIGNED_CHAR;
        else if constexpr (std::is_same_v<T, unsigned char>) return MPI_UNSIGNED_CHAR;
        else if constexpr (std::is_same_v<T, short>) return MPI_SHORT;
        else if constexpr (std::is_same_v<T, unsigned short>) return MPI_UNSIGNED_SHORT;
        else if constexpr (std::is_same_v<T, int>) return MPI_INT;
        else if constexpr (std::is_same_v<T, unsigned int>) return MPI_UNSIGNED;
        else if constexpr (std::is_same_v<T, long>) return MPI_LONG;
        else if constexpr (std::is_same_v<T, unsigned long>) return MPI_UNSIGNED_LONG;
        else if constexpr (std::is_same_v<T, long long>) return MPI_LONG_LONG;
        else if constexpr (std::is_same_v<T, unsigned long long>) return MPI_UNSIGNED_LONG_LONG;
        else if constexpr (std::is_same_v<T, float>) return MPI_FLOAT;
        else if constexpr (std::is_same_v<T, double>) return MPI_DOUBLE;
        else if constexpr (std::is_same_v<T, long double>) return MPI_LONG_DOUBLE;
        else static_assert(sizeof(T) == 0, "magmaMPI: no MPI datatype mapping for this element type");
    }

    static MPI_Op mpi_op(Op const op) noexcept {
        switch (op) {
            case Op::max: return MPI_MAX;
            case Op::min: return MPI_MIN;
            case Op::sum: return MPI_SUM;
        }
        return MPI_OP_NULL;
    }

    magmaMPI(int const mpi_rank, int const n_nodes, MPI_Comm const mpi_comm) noexcept :
            rank(mpi_rank), n_nodes(n_nodes), comm(mpi_comm) {}
#else
    magmaMPI(int const mpi_rank, int const n_nodes) noexcept :
            rank(mpi_rank), n_nodes(n_nodes) {}
#endif

    void require(bool const condition, char const *message) const noexcept {
        if (!condition) {
            std::fprintf(stderr, "magmaMPI (rank %d): %s\n", rank, message);
#ifdef MPI_ON
            MPI_Abort(comm, 1);
#endif
            std::abort();
        }
    }

#if defined(MPI_ON) && defined(CHECKS_ON)
    template<typename T>
    void require_same(d_vec<T> const &v_buf, char const *const call) const noexcept {
        std::uint64_t const sum = magma_checksum(v_buf, 0, v_buf.size());
        std::uint64_t lowest = sum, highest = sum;
        MPI_Allreduce(MPI_IN_PLACE, &lowest, 1, MPI_UINT64_T, MPI_MIN, comm);
        MPI_Allreduce(MPI_IN_PLACE, &highest, 1, MPI_UINT64_T, MPI_MAX, comm);
        require(lowest == highest, (std::string(call) + " left the ranks with different values: MPI did not deliver "
                "a buffer intact").c_str());
    }
#endif

    bool all_ok(std::string const &error) const {
        int const first = allReduce(error.empty() ? n_nodes : rank, Op::min);
        if (rank == first) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
        }
        return first == n_nodes;
    }

    [[noreturn]] static void exit_failure() {
        finalize();
        std::exit(EXIT_FAILURE);
    }

    void set_block(magmaData &data) const noexcept {
        data.offset = magma_util::get_block_offset<std::size_t>(rank, data.n_total, n_nodes);
        data.n_coord = magma_util::get_block_size<std::size_t>(rank, data.n_total, n_nodes);
    }

#ifdef HDF5_ON
    struct h5_id {
        hid_t id = -1;
        herr_t (*const close)(hid_t);
        explicit h5_id(herr_t (*const close_fn)(hid_t)) noexcept : close(close_fn) {}
        h5_id(h5_id const &) = delete;
        h5_id &operator=(h5_id const &) = delete;
        ~h5_id() { if (id >= 0) close(id); }
    };

    struct h5_quiet {
        H5E_auto2_t print = nullptr;
        void *print_data = nullptr;
        h5_quiet() noexcept {
            H5Eget_auto2(H5E_DEFAULT, &print, &print_data);
            H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
        }
        h5_quiet(h5_quiet const &) = delete;
        h5_quiet &operator=(h5_quiet const &) = delete;
        ~h5_quiet() { H5Eset_auto2(H5E_DEFAULT, print, print_data); }
    };

    bool read_hdf5(std::string const &path, std::string const &dataset_name, magmaData &data) const {
        h5_quiet const quiet;
        std::string const name = path + ": data set '" + dataset_name + "'";
        h5_id fapl(H5Pclose), file(H5Fclose), dataset(H5Dclose), file_space(H5Sclose), type(H5Tclose);
        fapl.id = H5Pcreate(H5P_FILE_ACCESS);
#if defined(MPI_ON) && defined(H5_HAVE_PARALLEL)
        H5Pset_fapl_mpio(fapl.id, comm, MPI_INFO_NULL);
#endif
        hsize_t dims[2] = {0, 0};
        std::string error = [&]() -> std::string {
            file.id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl.id);
            if (file.id < 0) return path + ": cannot be opened as an HDF5 file";
            dataset.id = H5Dopen2(file.id, dataset_name.c_str(), H5P_DEFAULT);
            if (dataset.id < 0) return name + " not found";
            file_space.id = H5Dget_space(dataset.id);
            if (H5Sget_simple_extent_ndims(file_space.id) != 2) return name + " is not 2-D (points x dimensions)";
            H5Sget_simple_extent_dims(file_space.id, dims, nullptr);
            if (dims[0] == 0 || dims[1] == 0) return name + " is empty";
            type.id = H5Dget_type(dataset.id);
            auto const type_class = H5Tget_class(type.id);
            if (type_class != H5T_FLOAT && type_class != H5T_INTEGER) return name + " is not numeric";
            return {};
        }();
        if (!all_ok(error)) {
            return false;
        }

        data.n_total = dims[0];
        data.n_dim = dims[1];
        set_block(data);
        hsize_t const start[2] = {data.offset, 0}, count[2] = {data.n_coord, data.n_dim};
        h5_id mem_space(H5Sclose), dxpl(H5Pclose);
        mem_space.id = H5Screate_simple(2, count, nullptr);
        if (data.n_coord > 0) {
            H5Sselect_hyperslab(file_space.id, H5S_SELECT_SET, start, nullptr, count, nullptr);
        } else {
            H5Sselect_none(file_space.id);
            H5Sselect_none(mem_space.id);
        }
        dxpl.id = H5Pcreate(H5P_DATASET_XFER);
#if defined(MPI_ON) && defined(H5_HAVE_PARALLEL)
        H5Pset_dxpl_mpio(dxpl.id, H5FD_MPIO_COLLECTIVE);
#endif
        h_vec<float> v_coord(data.n_coord * data.n_dim);
        float none;
        error = H5Dread(dataset.id, H5T_NATIVE_FLOAT, mem_space.id, file_space.id, dxpl.id,
                v_coord.empty() ? &none : v_coord.data()) < 0 ? name + ": read failed" : "";
        if (!all_ok(error)) {
            return false;
        }
        data.v_coord = std::move(v_coord);
        return true;
    }

    std::string write_hdf5_block(std::string const &path, magmaData const &data, h_vec<std::int64_t> const &v_cluster,
            h_vec<std::uint8_t> const &v_core, bool const create, [[maybe_unused]] bool const together) const {
        h5_quiet const quiet;
        h5_id fapl(H5Pclose), dxpl(H5Pclose), file(H5Fclose);
        fapl.id = H5Pcreate(H5P_FILE_ACCESS);
        dxpl.id = H5Pcreate(H5P_DATASET_XFER);
#if defined(MPI_ON) && defined(H5_HAVE_PARALLEL)
        if (together) {
            H5Pset_fapl_mpio(fapl.id, comm, MPI_INFO_NULL);
            H5Pset_dxpl_mpio(dxpl.id, H5FD_MPIO_COLLECTIVE);
        }
#endif
        file.id = create ? H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl.id)
                         : H5Fopen(path.c_str(), H5F_ACC_RDWR, fapl.id);
        if (file.id < 0) {
            return path + ": cannot be written as an HDF5 file";
        }
        hsize_t const n_total = data.n_total, start = data.offset, count = data.n_coord;
        struct label_set {
            char const *name;
            hid_t file_type, memory_type;
            void const *values;
        };
        label_set const sets[2] = {{"Clusters", H5T_STD_I64LE, H5T_NATIVE_INT64, v_cluster.data()},
                                   {"Core", H5T_STD_U8LE, H5T_NATIVE_UINT8, v_core.data()}};
        for (label_set const &set : sets) {
            h5_id file_space(H5Sclose), mem_space(H5Sclose), dataset(H5Dclose);
            file_space.id = H5Screate_simple(1, &n_total, nullptr);
            dataset.id = create ? H5Dcreate2(file.id, set.name, set.file_type, file_space.id, H5P_DEFAULT, H5P_DEFAULT,
                                             H5P_DEFAULT)
                                : H5Dopen2(file.id, set.name, H5P_DEFAULT);
            if (dataset.id < 0) {
                return path + ": data set '" + set.name + "' cannot be written";
            }
            mem_space.id = H5Screate_simple(1, &count, nullptr);
            if (count > 0) {
                H5Sselect_hyperslab(file_space.id, H5S_SELECT_SET, &start, nullptr, &count, nullptr);
            } else {
                H5Sselect_none(file_space.id);
                H5Sselect_none(mem_space.id);
            }
            std::int64_t none = 0;
            if (H5Dwrite(dataset.id, set.memory_type, mem_space.id, file_space.id, dxpl.id,
                         count > 0 ? set.values : &none) < 0) {
                return path + ": writing data set '" + set.name + "' failed";
            }
        }
        return {};
    }
#endif

    std::string write_bin_block(std::string const &path, magmaData const &data, h_vec<std::int64_t> const &v_cluster,
            h_vec<std::uint8_t> const &v_core, bool const create) const {
        std::fstream file(path, create ? std::ios::out | std::ios::binary | std::ios::trunc
                                       : std::ios::in | std::ios::out | std::ios::binary);
        if (!file) {
            return path + ": cannot be written";
        }
        auto const n_total = static_cast<std::int64_t>(data.n_total);
        if (create) {
            file.write(reinterpret_cast<char const *>(&n_total), sizeof(n_total));
        }
        file.seekp(static_cast<std::streamoff>(sizeof(std::int64_t) * (1 + data.offset)));
        file.write(reinterpret_cast<char const *>(v_cluster.data()),
                   static_cast<std::streamsize>(sizeof(std::int64_t) * v_cluster.size()));
        file.seekp(static_cast<std::streamoff>(sizeof(std::int64_t) * (1 + data.n_total) + data.offset));
        file.write(reinterpret_cast<char const *>(v_core.data()), static_cast<std::streamsize>(v_core.size()));
        return file ? "" : path + ": writing failed";
    }

public:
    int const rank, n_nodes;
#ifdef MPI_ON
    MPI_Comm const comm;
#endif

    int to_count(std::size_t const n) const noexcept {
        require(n <= static_cast<std::size_t>(INT_MAX),
                "more elements than the int counts of MPI hold: run with more ranks");
        return static_cast<int>(n);
    }

    template<typename T>
    void allGather([[maybe_unused]] d_vec<T> &v_buf) const noexcept {
#ifdef MPI_ON
        if (n_nodes == 1) return;
        require(v_buf.size() % static_cast<std::size_t>(n_nodes) == 0,
                "allGather: v_buf size must be a multiple of the number of ranks");
        T *const p_buf = to_stage(v_buf);
        MPI_Allgather(MPI_IN_PLACE, 0, mpi_type<T>(), p_buf, to_count(v_buf.size() / n_nodes), mpi_type<T>(), comm);
        from_stage(p_buf, v_buf);
#ifdef CHECKS_ON
        require_same(v_buf, "allGather");
#endif
#endif
    }

    template<typename T>
    void allGatherv([[maybe_unused]] d_vec<T> &v_buf, [[maybe_unused]] s_vec<int> const &v_size,
            [[maybe_unused]] s_vec<int> const &v_offset) const noexcept {
#ifdef MPI_ON
        if (n_nodes == 1) return;
        require(v_size.size() == static_cast<std::size_t>(n_nodes) && v_offset.size() == static_cast<std::size_t>(n_nodes),
                "allGatherv: v_size and v_offset need one entry per rank");
        for (int i = 0; i < n_nodes; ++i) {
            require(v_size[i] >= 0 && v_offset[i] >= 0 &&
                    static_cast<std::size_t>(v_offset[i]) + static_cast<std::size_t>(v_size[i]) <= v_buf.size(),
                    "allGatherv: a block lies outside v_buf");
        }
        T *const p_buf = to_stage(v_buf);
        MPI_Allgatherv(MPI_IN_PLACE, 0, mpi_type<T>(), p_buf, v_size.data(), v_offset.data(), mpi_type<T>(), comm);
        from_stage(p_buf, v_buf);
#ifdef CHECKS_ON
        require_same(v_buf, "allGatherv");
#endif
#endif
    }

    [[nodiscard]] s_vec<int> allToAll(s_vec<int> const &v_send) const noexcept {
        s_vec<int> v_recv(v_send);
#ifdef MPI_ON
        if (n_nodes > 1) {
            require(v_send.size() == static_cast<std::size_t>(n_nodes), "allToAll: one count per rank");
            MPI_Alltoall(v_send.data(), 1, MPI_INT, v_recv.data(), 1, MPI_INT, comm);
        }
#endif
        return v_recv;
    }

    template<typename T>
    void allToAllv(d_vec<T> const &v_send, s_vec<int> const &v_send_size, s_vec<int> const &v_send_offset,
            d_vec<T> &v_recv, s_vec<int> const &v_recv_size, s_vec<int> const &v_recv_offset) const noexcept {
        v_recv.resize(static_cast<std::size_t>(v_recv_offset.back()) + static_cast<std::size_t>(v_recv_size.back()));
#ifdef MPI_ON
        if (n_nodes > 1) {
            T const *p_send = raw_ptr(v_send);
            T *p_recv = raw_ptr(v_recv);
            if (staged) {
                T *const p_staged = room<T>(stage_send, v_send.size());
                par::copy_bytes(raw_ptr(v_send), p_staged, v_send.size() * sizeof(T));
                p_send = p_staged;
                p_recv = room<T>(stage_recv, v_recv.size());
            }
            MPI_Alltoallv(p_send, v_send_size.data(), v_send_offset.data(), mpi_type<T>(),
                    p_recv, v_recv_size.data(), v_recv_offset.data(), mpi_type<T>(), comm);
            if (staged) {
                par::copy_bytes(p_recv, raw_ptr(v_recv), v_recv.size() * sizeof(T));
            }
#ifdef CHECKS_ON
            auto const n = static_cast<std::size_t>(n_nodes);
            s_vec<std::uint64_t> v_sent(n), v_expected(n);
            for (std::size_t r = 0; r < n; ++r) {
                auto const begin = static_cast<std::size_t>(v_send_offset[r]);
                v_sent[r] = magma_checksum(v_send, begin, begin + static_cast<std::size_t>(v_send_size[r]));
            }
            MPI_Alltoall(v_sent.data(), 1, MPI_UINT64_T, v_expected.data(), 1, MPI_UINT64_T, comm);
            for (std::size_t r = 0; r < n; ++r) {
                auto const begin = static_cast<std::size_t>(v_recv_offset[r]);
                auto const end = begin + static_cast<std::size_t>(v_recv_size[r]);
                require(magma_checksum(v_recv, begin, end) == v_expected[r],
                        ("allToAllv: the values received from rank " + std::to_string(r)
                        + " are not those it sent: MPI did not deliver a buffer intact").c_str());
            }
#endif
            return;
        }
#endif
        par::copy(v_send, static_cast<std::size_t>(v_send_offset[0]),
                static_cast<std::size_t>(v_send_offset[0]) + static_cast<std::size_t>(v_send_size[0]), v_recv,
                static_cast<std::size_t>(v_recv_offset[0]));
    }

    template<typename T>
    void allReduce([[maybe_unused]] d_vec<T> &v_buf, [[maybe_unused]] Op const op) const noexcept {
#ifdef MPI_ON
        if (n_nodes == 1) return;
        T *const p_buf = to_stage(v_buf);
        MPI_Allreduce(MPI_IN_PLACE, p_buf, to_count(v_buf.size()), mpi_type<T>(), mpi_op(op), comm);
        from_stage(p_buf, v_buf);
#ifdef CHECKS_ON
        require_same(v_buf, "allReduce");
#endif
#endif
    }

    template<typename T> requires std::is_arithmetic_v<T>
    T allReduce(T value, [[maybe_unused]] Op const op) const noexcept {
#ifdef MPI_ON
        if (n_nodes > 1) {
            MPI_Allreduce(MPI_IN_PLACE, &value, 1, mpi_type<T>(), mpi_op(op), comm);
        }
#endif
        return value;
    }

    static void init(int *argc, char ***argv) noexcept {
#ifdef CUDA_ON
        int local_rank = 0;
        for (char const *const name : {"SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID"}) {
            if (char const *const value = std::getenv(name)) {
                local_rank = std::atoi(value);
                break;
            }
        }
        if (!par::use_device(local_rank)) {
            std::fprintf(stderr, "error: this process sees no GPU\n");
            std::exit(EXIT_FAILURE);
        }
#endif
#ifdef MPI_ON
        int provided;
        MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided);
        if (provided < MPI_THREAD_FUNNELED) {
            std::fprintf(stderr, "magmaMPI: the MPI library does not support MPI_THREAD_FUNNELED\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
#endif
        ranks_sharing_memory();
        if (*argc > 1 && (*argv)[*argc - 1][0] != '-' && (*argc == 2 || (*argv)[*argc - 2][0] != '-')) {
            input_file = (*argv)[*argc - 1];
        }
    }

    magmaData load_input(std::string const &dataset_name = "DBSCAN") const {
        if (!all_ok(input_file.empty() ? "no input file: give a .bin or .h5 file as the last argument" : "")) {
            exit_failure();
        }
        return load_data(input_file, dataset_name);
    }

    static std::string label_file_error(std::string const &path) {
        auto const extension = std::filesystem::path(path).extension();
        if (!input_file.empty() &&
            std::filesystem::weakly_canonical(path) == std::filesystem::weakly_canonical(input_file)) {
            return path + ": the labels would overwrite the input";
        }
        if (extension == ".bin") {
            return {};
        }
        if (extension == ".h5" || extension == ".hdf5" || extension == ".hdf") {
#ifdef HDF5_ON
            return {};
#else
            return path + ": HDF5 output needs a build with HDF5 (CMake did not find it)";
#endif
        }
        return path + ": unknown label file format (use .h5, .hdf5 or .bin)";
    }

    bool write_labels(std::string const &path, magmaData const &data, h_vec<std::int64_t> const &v_cluster,
            h_vec<std::uint8_t> const &v_core) const {
        if (!all_ok(label_file_error(path))) {
            return false;
        }
#if defined(HDF5_ON) && defined(MPI_ON) && defined(H5_HAVE_PARALLEL)
        if (std::filesystem::path(path).extension() != ".bin") {
            return all_ok(write_hdf5_block(path, data, v_cluster, v_core, true, true));
        }
#endif
        for (int turn = 0; turn < n_nodes; ++turn) {
            std::string error;
            if (rank == turn) {
                error = std::filesystem::path(path).extension() == ".bin"
                        ? write_bin_block(path, data, v_cluster, v_core, turn == 0)
#ifdef HDF5_ON
                        : write_hdf5_block(path, data, v_cluster, v_core, turn == 0, false);
#else
                        : std::string{};
#endif
            }
            if (!all_ok(error)) {
                return false;
            }
        }
        return true;
    }

    magmaData load_data(std::string const &path, [[maybe_unused]] std::string const &dataset_name = "DBSCAN") const {
        auto const extension = std::filesystem::path(path).extension();
        bool const is_bin = extension == ".bin";
        bool const is_hdf5 = extension == ".h5" || extension == ".hdf5" || extension == ".hdf";
        std::string error;
        if (!is_bin && !is_hdf5) {
            error = path + ": unknown input format (use .bin, .h5 or .hdf5)";
        } else if (!std::filesystem::is_regular_file(path)) {
            error = path + ": no such file";
        }
        if (!all_ok(error)) {
            exit_failure();
        }

        magmaData data;
        bool ok;
        if (is_bin) {
            h_vec<float> v_coord;
            ok = all_ok(magma_util::read_input_bin(path, v_coord, data.n_total, data.n_dim, rank, n_nodes));
            set_block(data);
            data.v_coord = std::move(v_coord);
        } else {
#ifdef HDF5_ON
            ok = read_hdf5(path, dataset_name, data);
#else
            ok = all_ok(path + ": HDF5 input needs a build with HDF5 (CMake did not find it)");
#endif
        }
        if (!ok) {
            exit_failure();
        }
        std::size_t const max_points = std::numeric_limits<std::uint32_t>::max();
        if (!all_ok(data.n_total > max_points ? path + ": " + std::to_string(data.n_total) + " points, more than the "
                + std::to_string(max_points) + " that 32-bit indices can number" : "")) {
            exit_failure();
        }
        return data;
    }

    static void finalize() noexcept {
        stage_send = d_vec<unsigned char>();
        stage_recv = d_vec<unsigned char>();
#ifdef MPI_ON
        MPI_Finalize();
#endif
    }

#ifdef MPI_ON
    static magmaMPI build(MPI_Comm const comm = MPI_COMM_WORLD) noexcept {
        int mpi_rank, mpi_size;
        MPI_Comm_rank(comm, &mpi_rank);
        MPI_Comm_size(comm, &mpi_size);
        return magmaMPI(mpi_rank, mpi_size, comm);
    }

    static magmaMPI self() noexcept { return build(MPI_COMM_SELF); }

    static int ranks_sharing_memory() noexcept {
        static int const n_rank = [] {
            MPI_Comm node, sharing;
            int size = 1;
            if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node) == MPI_SUCCESS) {
                if (MPI_Comm_split(node, par::memory_id(), 0, &sharing) == MPI_SUCCESS) {
                    MPI_Comm_size(sharing, &size);
                    MPI_Comm_free(&sharing);
                }
                MPI_Comm_free(&node);
            }
            return size;
        }();
        return n_rank;
    }
#else
    static magmaMPI build() noexcept {
        return magmaMPI(0, 1);
    }

    static magmaMPI self() noexcept { return build(); }

    static int ranks_sharing_memory() noexcept { return 1; }
#endif
};

#endif
