// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ernir Erlingsson

#ifndef LAZYDBC_PARTITION_H
#define LAZYDBC_PARTITION_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include "util/magma_mpi.h"
#include "util/magma_util.h"

struct region_cuts {
    s_vec<int> v_dim, v_child;
    s_vec<float> v_cut;
    s_vec<std::uint32_t> v_cut_id;
};

struct cuts_view {
    int const *p_dim, *p_child;
    float const *p_cut;
    std::uint32_t const *p_cut_id;

    [[nodiscard]] MAGMA_FN int rank_of(float const *const p_x, std::uint32_t const g) const noexcept {
        for (int k = 0;;) {
            float const x = p_x[p_dim[k]];
            int const child = p_child[2 * k + (x < p_cut[k] || (x == p_cut[k] && g < p_cut_id[k]) ? 0 : 1)];
            if (child < 0) {
                return -1 - child;
            }
            k = child;
        }
    }
};

inline region_cuts cut_regions(h_vec<float> const &v_coord, h_vec<std::uint32_t> const &v_gid,
        std::size_t const n_dim, std::size_t const n_rank, double const eps) {
    region_cuts cuts;
    std::size_t const n_sample = v_gid.size();
    struct region {
        std::size_t node, rank_begin, rank_end;
        s_vec<double> v_low, v_high;
        s_vec<s_vec<std::uint32_t>> v_own;
        s_vec<std::uint32_t> v_near;
    };
    auto const add_node = [&]() {
        cuts.v_dim.push_back(0);
        cuts.v_cut.push_back(0);
        cuts.v_cut_id.push_back(0);
        cuts.v_child.insert(cuts.v_child.end(), 2, 0);
        return cuts.v_dim.size() - 1;
    };
    auto const coord = [&](std::uint32_t const i, std::size_t const d) {
        return static_cast<double>(v_coord[i * n_dim + d]);
    };
    auto const is_near = [&](std::uint32_t const i, region const &r) {
        double sum = 0;
        for (std::size_t d = 0; d < n_dim; ++d) {
            double const x = coord(i, d);
            double const diff = x < r.v_low[d] ? r.v_low[d] - x : x > r.v_high[d] ? x - r.v_high[d] : 0;
            sum += diff * diff;
        }
        return sum <= eps * eps;
    };
    double const inf = std::numeric_limits<double>::infinity();
    s_vec<region> v_todo(1);
    v_todo[0] = {add_node(), 0, n_rank, s_vec<double>(n_dim, -inf), s_vec<double>(n_dim, inf),
                 s_vec<s_vec<std::uint32_t>>(n_dim, s_vec<std::uint32_t>(n_sample)), {}};
    struct key {
        float x;
        std::uint32_t gid, index;
    };
    s_vec<key> v_key(n_sample);
    for (std::size_t d = 0; d < n_dim; ++d) {
        for (std::uint32_t i = 0; i < n_sample; ++i) {
            v_key[i] = {v_coord[i * n_dim + d], v_gid[i], i};
        }
        std::sort(v_key.begin(), v_key.end(), [](key const &a, key const &b) {
            return a.x < b.x || (a.x == b.x && a.gid < b.gid);
        });
        std::transform(v_key.begin(), v_key.end(), v_todo[0].v_own[d].begin(), [](key const &k) { return k.index; });
    }
    s_vec<std::uint8_t> v_upper(n_sample);
    s_vec<double> v_x, v_near_x;
    while (!v_todo.empty()) {
        region const r = std::move(v_todo.back());
        v_todo.pop_back();
        std::size_t const n_own = r.v_own[0].size(), n_near = r.v_near.size();
        std::size_t const n_low = (r.rank_end - r.rank_begin) / 2, n_high = r.rank_end - r.rank_begin - n_low;
        std::size_t dim = 0, cut = n_own * n_low / (n_low + n_high);
        std::uint64_t fewest = std::numeric_limits<std::uint64_t>::max(), evenest = fewest;
        double widest = -1;
        for (std::size_t d = 0; d < n_dim && n_own > 1; ++d) {
            v_x.resize(n_own);
            v_near_x.resize(n_near);
            std::transform(r.v_own[d].begin(), r.v_own[d].end(), v_x.begin(),
                    [&](std::uint32_t const i) { return coord(i, d); });
            std::transform(r.v_near.begin(), r.v_near.end(), v_near_x.begin(),
                    [&](std::uint32_t const i) { return coord(i, d); });
            std::sort(v_near_x.begin(), v_near_x.end());
            double const extent = v_x.back() - v_x.front();
            std::size_t own_low = 0, near_low = 0, own_below = 0, near_below = 0;
            for (std::size_t k = 1; k < n_own; ++k) {
                double const x = v_x[k];
                for (; own_low < n_own && v_x[own_low] < x + eps; ++own_low) {}
                for (; near_low < n_near && v_near_x[near_low] < x + eps; ++near_low) {}
                for (; v_x[own_below] < x - eps; ++own_below) {}
                for (; near_below < n_near && v_near_x[near_below] < x - eps; ++near_below) {}
                std::uint64_t const fuller = std::max<std::uint64_t>((own_low + near_low) * n_high,
                        (n_own - own_below + n_near - near_below) * n_low);
                std::uint64_t const below = k * n_high, above = (n_own - k) * n_low;
                std::uint64_t const uneven = below > above ? below - above : above - below;
                if (fuller < fewest || (fuller == fewest && (extent > widest ||
                        (extent == widest && uneven < evenest)))) {
                    fewest = fuller;
                    widest = extent;
                    evenest = uneven;
                    dim = d;
                    cut = k;
                }
            }
        }
        s_vec<std::uint32_t> const &v_order = r.v_own[dim];
        bool const has_cut = cut < n_own;
        cuts.v_dim[r.node] = static_cast<int>(dim);
        cuts.v_cut[r.node] = has_cut ? v_coord[v_order[cut] * n_dim + dim] : std::numeric_limits<float>::max();
        cuts.v_cut_id[r.node] = has_cut ? v_gid[v_order[cut]] : std::numeric_limits<std::uint32_t>::max();
        for (std::size_t j = 0; j < n_own; ++j) {
            v_upper[v_order[j]] = j >= cut;
        }
        for (std::size_t side = 0; side < 2; ++side) {
            std::size_t const rank_begin = side == 0 ? r.rank_begin : r.rank_begin + n_low;
            std::size_t const rank_end = side == 0 ? r.rank_begin + n_low : r.rank_end;
            if (rank_end - rank_begin == 1) {
                cuts.v_child[2 * r.node + side] = -1 - static_cast<int>(rank_begin);
                continue;
            }
            region half{add_node(), rank_begin, rank_end, r.v_low, r.v_high, s_vec<s_vec<std::uint32_t>>(n_dim), {}};
            cuts.v_child[2 * r.node + side] = static_cast<int>(half.node);
            (side == 0 ? half.v_high : half.v_low)[dim] = static_cast<double>(cuts.v_cut[r.node]);
            for (std::size_t d = 0; d < n_dim; ++d) {
                std::copy_if(r.v_own[d].begin(), r.v_own[d].end(), std::back_inserter(half.v_own[d]),
                        [&](std::uint32_t const i) { return v_upper[i] == side; });
            }
            if (side == 0) {
                for (std::size_t j = cut; j < n_own && is_near(v_order[j], half); ++j) {
                    half.v_near.push_back(v_order[j]);
                }
            } else {
                for (std::size_t j = cut; j-- > 0 && is_near(v_order[j], half);) {
                    half.v_near.push_back(v_order[j]);
                }
            }
            std::copy_if(r.v_near.begin(), r.v_near.end(), std::back_inserter(half.v_near),
                    [&](std::uint32_t const i) { return is_near(i, half); });
            v_todo.push_back(std::move(half));
        }
    }
    return cuts;
}

struct exchange_plan {
    d_vec<std::uint32_t> v_order;
    s_vec<int> v_send_size, v_send_offset, v_recv_size, v_recv_offset;
};

inline exchange_plan plan_exchange(magmaMPI const &mpi, d_vec<int> &v_dest) noexcept {
    std::size_t const n = v_dest.size(), n_rank = static_cast<std::size_t>(mpi.n_nodes);
    mpi.to_count(n);
    exchange_plan plan;
    plan.v_order.resize(n);
    par::iota(plan.v_order, 0, n, 0);
    par::sort_by_key(v_dest, plan.v_order, 0, n);
    d_vec<int> v_rank(n_rank + 1), v_start(n_rank + 1);
    par::iota(v_rank, 0, n_rank + 1, 0);
    par::lower_bound(v_dest, 0, n, v_rank, 0, n_rank + 1, v_start, 0);
    h_vec<int> const h_start = v_start;
    plan.v_send_size.resize(n_rank);
    plan.v_send_offset.resize(n_rank);
    for (std::size_t r = 0; r < n_rank; ++r) {
        plan.v_send_offset[r] = h_start[r];
        plan.v_send_size[r] = h_start[r + 1] - h_start[r];
    }
    plan.v_recv_size = mpi.allToAll(plan.v_send_size);
    plan.v_recv_offset.resize(n_rank);
    std::size_t n_recv = 0;
    for (std::size_t r = 0; r < n_rank; ++r) {
        plan.v_recv_offset[r] = mpi.to_count(n_recv);
        n_recv += static_cast<std::size_t>(plan.v_recv_size[r]);
    }
    mpi.to_count(n_recv);
    return plan;
}

template <typename V>
d_vec<typename std::remove_cvref_t<V>::value_type> exchange(magmaMPI const &mpi, exchange_plan const &plan,
        V &&v_item, std::size_t const unit) noexcept {
    using T = typename std::remove_cvref_t<V>::value_type;
    std::size_t const n = plan.v_order.size();
    d_vec<T> v_send(n * unit), v_recv;
    T const *const p_item = raw_ptr(v_item);
    std::uint32_t const *const p_order = raw_ptr(plan.v_order);
    T *const p_send = raw_ptr(v_send);
    par::for_each(0, n * unit, [=] MAGMA_FN (std::size_t const k) {
        p_send[k] = p_item[p_order[k / unit] * unit + k % unit];
    });
    if constexpr (!std::is_lvalue_reference_v<V>) {
        v_item = d_vec<T>();
    }
    auto const scaled = [&](s_vec<int> v) {
        for (int &x : v) {
            x = mpi.to_count(static_cast<std::size_t>(x) * unit);
        }
        return v;
    };
    mpi.allToAllv(v_send, scaled(plan.v_send_size), scaled(plan.v_send_offset), v_recv, scaled(plan.v_recv_size),
            scaled(plan.v_recv_offset));
    return v_recv;
}

inline d_vec<std::uint32_t> partition_points(magmaMPI const &mpi, magmaData &data, double const eps) noexcept {
    std::size_t const n_rank = static_cast<std::size_t>(mpi.n_nodes), n_dim = data.n_dim, n_coord = data.n_coord;
    auto const rank = static_cast<std::size_t>(mpi.rank);
    d_vec<std::uint32_t> v_gid(n_coord);
    par::iota(v_gid, 0, n_coord, static_cast<std::uint32_t>(data.offset));
    if (n_rank == 1) {
        return v_gid;
    }
    std::size_t const n_own = std::min<std::size_t>(n_coord, 2048);
    d_vec<int> v_count(n_rank, 0);
    par::fill(v_count, rank, rank + 1, static_cast<int>(n_own));
    mpi.allGather(v_count);
    h_vec<int> const h_count = v_count;
    s_vec<int> v_size(h_count.begin(), h_count.end()), v_offset(n_rank, 0);
    s_vec<int> v_coord_size(n_rank), v_coord_offset(n_rank);
    std::partial_sum(v_size.begin(), v_size.end() - 1, v_offset.begin() + 1);
    for (std::size_t r = 0; r < n_rank; ++r) {
        v_coord_size[r] = v_size[r] * static_cast<int>(n_dim);
        v_coord_offset[r] = v_offset[r] * static_cast<int>(n_dim);
    }
    auto const n_sample = static_cast<std::size_t>(v_offset.back() + v_size.back());
    auto const own = static_cast<std::size_t>(v_offset[rank]);
    d_vec<float> v_sample_coord(n_sample * n_dim);
    d_vec<std::uint32_t> v_sample_gid(n_sample);
    float const *const p_coord = raw_ptr(data.v_coord);
    std::uint32_t const *const p_gid = raw_ptr(v_gid);
    float *const p_sample_coord = raw_ptr(v_sample_coord);
    std::uint32_t *const p_sample_gid = raw_ptr(v_sample_gid);
    par::for_each(0, n_own, [=] MAGMA_FN (std::size_t const s) {
        std::size_t const i = s * n_coord / n_own;
        for (std::size_t d = 0; d < n_dim; ++d) {
            p_sample_coord[(own + s) * n_dim + d] = p_coord[i * n_dim + d];
        }
        p_sample_gid[own + s] = p_gid[i];
    });
    mpi.allGatherv(v_sample_coord, v_coord_size, v_coord_offset);
    mpi.allGatherv(v_sample_gid, v_size, v_offset);
    region_cuts const cuts = cut_regions(h_vec<float>(v_sample_coord), h_vec<std::uint32_t>(v_sample_gid), n_dim,
            n_rank, eps);
    d_vec<int> const v_dim = h_vec<int>(cuts.v_dim.begin(), cuts.v_dim.end());
    d_vec<int> const v_child = h_vec<int>(cuts.v_child.begin(), cuts.v_child.end());
    d_vec<float> const v_cut = h_vec<float>(cuts.v_cut.begin(), cuts.v_cut.end());
    d_vec<std::uint32_t> const v_cut_id = h_vec<std::uint32_t>(cuts.v_cut_id.begin(), cuts.v_cut_id.end());
    cuts_view const regions{raw_ptr(v_dim), raw_ptr(v_child), raw_ptr(v_cut), raw_ptr(v_cut_id)};
    d_vec<int> v_dest(n_coord);
    int *const p_dest = raw_ptr(v_dest);
    par::for_each(0, n_coord, [=] MAGMA_FN (std::size_t const i) {
        p_dest[i] = regions.rank_of(p_coord + i * n_dim, p_gid[i]);
    });
    exchange_plan const plan = plan_exchange(mpi, v_dest);
    data.v_coord = exchange(mpi, plan, std::move(data.v_coord), n_dim);
    data.n_coord = data.v_coord.size() / n_dim;
    return exchange(mpi, plan, std::move(v_gid), 1);
}

inline void labels_to_blocks(magmaMPI const &mpi, std::size_t const n_total, d_vec<std::uint32_t> const &v_gid,
        d_vec<std::int64_t> &v_cluster, d_vec<std::uint8_t> &v_core) noexcept {
    std::size_t const n_rank = static_cast<std::size_t>(mpi.n_nodes), n = v_gid.size();
    std::size_t const block = n_total / n_rank, n_larger = n_total % n_rank;
    d_vec<int> v_dest(n);
    int *const p_dest = raw_ptr(v_dest);
    std::uint32_t const *const p_gid = raw_ptr(v_gid);
    par::for_each(0, n, [=] MAGMA_FN (std::size_t const i) {
        std::size_t const g = p_gid[i], n_first = n_larger * (block + 1);
        p_dest[i] = static_cast<int>(g < n_first ? g / (block + 1) : n_larger + (g - n_first) / block);
    });
    exchange_plan const plan = plan_exchange(mpi, v_dest);
    d_vec<std::uint32_t> const v_recv_gid = exchange(mpi, plan, v_gid, 1);
    d_vec<std::int64_t> const v_recv_cluster = exchange(mpi, plan, std::move(v_cluster), 1);
    d_vec<std::uint8_t> const v_recv_core = exchange(mpi, plan, std::move(v_core), 1);
    auto const rank = static_cast<std::size_t>(mpi.rank);
    std::size_t const offset = magma_util::get_block_offset(rank, n_total, n_rank);
    v_cluster.resize(v_recv_gid.size());
    v_core.resize(v_recv_gid.size());
    std::uint32_t const *const p_recv_gid = raw_ptr(v_recv_gid);
    std::int64_t const *const p_recv_cluster = raw_ptr(v_recv_cluster);
    std::uint8_t const *const p_recv_core = raw_ptr(v_recv_core);
    std::int64_t *const p_cluster = raw_ptr(v_cluster);
    std::uint8_t *const p_core = raw_ptr(v_core);
    par::for_each(0, v_recv_gid.size(), [=] MAGMA_FN (std::size_t const k) {
        p_cluster[p_recv_gid[k] - offset] = p_recv_cluster[k];
        p_core[p_recv_gid[k] - offset] = p_recv_core[k];
    });
}

#endif
