// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ernir Erlingsson

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include "util/magma_mpi.h"
#include "util/magma_util.h"
#include "util/magma_config.h"
#include "partition.h"

#ifdef FLOAT_DIST_ON
using dist_t = float;
#else
using dist_t = double;
#endif

[[nodiscard]] inline dist_t squared(double const radius) noexcept { return static_cast<dist_t>(radius * radius); }

struct points_view {
    float const *p_coord;
    std::size_t n_coord, n_dim;

    [[nodiscard]] MAGMA_FN float const *point(std::size_t const i) const noexcept { return p_coord + i * n_dim; }

    [[nodiscard]] MAGMA_FN dist_t dist_sq(std::size_t const i, float const *const p_other) const noexcept {
        float const *const p_i = point(i);
        dist_t sum = 0;
        for (std::size_t d = 0; d < n_dim; ++d) {
            dist_t const diff = static_cast<dist_t>(p_i[d]) - static_cast<dist_t>(p_other[d]);
            sum += diff * diff;
        }
        return sum;
    }

    [[nodiscard]] MAGMA_FN dist_t dist_sq(std::size_t const i, std::size_t const j) const noexcept {
        return dist_sq(i, point(j));
    }

    [[nodiscard]] MAGMA_FN dist_t box_dist_sq(std::size_t const i, float const *const p_min,
            float const *const p_max) const noexcept {
        float const *const p_i = point(i);
        dist_t sum = 0;
        for (std::size_t d = 0; d < n_dim; ++d) {
            float const nearest = p_i[d] < p_min[d] ? p_min[d] : p_i[d] > p_max[d] ? p_max[d] : p_i[d];
            dist_t const diff = static_cast<dist_t>(p_i[d]) - static_cast<dist_t>(nearest);
            sum += diff * diff;
        }
        return sum;
    }

    [[nodiscard]] MAGMA_FN dist_t box_far_dist_sq(std::size_t const i, float const *const p_min,
            float const *const p_max) const noexcept {
        float const *const p_i = point(i);
        dist_t sum = 0;
        for (std::size_t d = 0; d < n_dim; ++d) {
            dist_t const below = static_cast<dist_t>(p_i[d]) - static_cast<dist_t>(p_min[d]);
            dist_t const above = static_cast<dist_t>(p_max[d]) - static_cast<dist_t>(p_i[d]);
            dist_t const diff = below > above ? below : above;
            sum += diff * diff;
        }
        return sum;
    }
};

[[nodiscard]] points_view view_of(magmaData const &data) noexcept {
    return {raw_ptr(data.v_coord), data.n_coord, data.n_dim};
}

enum class point_type: std::int8_t { Unknown, Noise, Border, Core };
enum class point_state : std::int8_t { Undefined, Lazy, Active, Needed, Selected, Done, Halo };
inline constexpr std::size_t NotClustered = std::numeric_limits<std::size_t>::max();

struct dbc_data {
    d_vec<std::size_t> v_cluster_id;
    d_vec<point_type> v_point_type;
    d_vec<point_state> v_point_state;
};

struct bounds_data {
    d_vec<float> v_min, v_max, v_rank_min, v_rank_max;
};

void calculate_data_bounds(magmaMPI const &mpi, points_view const points, bounds_data &bounds) noexcept {
    std::size_t const n_dim = points.n_dim;
    bounds.v_min.resize(n_dim);
    par::fill(bounds.v_min, 0, n_dim, std::numeric_limits<float>::max());
    bounds.v_max.resize(n_dim);
    par::fill(bounds.v_max, 0, n_dim, std::numeric_limits<float>::lowest());
    float *const p_min = raw_ptr(bounds.v_min);
    float *const p_max = raw_ptr(bounds.v_max);
    par::for_each(0, points.n_coord * n_dim, [=] MAGMA_FN (std::size_t const i) {
        par::atomic_min(&p_min[i % n_dim], points.p_coord[i]);
        par::atomic_max(&p_max[i % n_dim], points.p_coord[i]);
    });
    auto const n_nodes = static_cast<std::size_t>(mpi.n_nodes), own = static_cast<std::size_t>(mpi.rank) * n_dim;
    bounds.v_rank_min.resize(n_nodes * n_dim);
    bounds.v_rank_max.resize(n_nodes * n_dim);
    par::copy(bounds.v_min, 0, n_dim, bounds.v_rank_min, own);
    par::copy(bounds.v_max, 0, n_dim, bounds.v_rank_max, own);
    mpi.allGather(bounds.v_rank_min);
    mpi.allGather(bounds.v_rank_max);
    mpi.allReduce(bounds.v_min, magmaMPI::Op::min);
    mpi.allReduce(bounds.v_max, magmaMPI::Op::max);
}

bool squared_distances_fit(bounds_data const &bounds) noexcept {
    h_vec<float> const v_min = bounds.v_min, v_max = bounds.v_max;
    dist_t diagonal_sq = 0;
    for (std::size_t d = 0; d < v_min.size(); ++d) {
        dist_t const extent = static_cast<dist_t>(v_max[d]) - static_cast<dist_t>(v_min[d]);
        diagonal_sq += extent * extent;
    }
    return std::isfinite(diagonal_sq);
}

struct grid_view {
    float const *p_origin;
    double side;
    std::size_t n_dim;

    [[nodiscard]] MAGMA_FN std::uint32_t index(double const x, std::size_t const d) const noexcept {
        return static_cast<std::uint32_t>((x - static_cast<double>(p_origin[d])) / side);
    }

    [[nodiscard]] MAGMA_FN bool differ(float const *const p_i, float const *const p_j,
            std::size_t const l) const noexcept {
        for (std::size_t d = 0; d < n_dim; ++d) {
            if (index(p_i[d], d) >> l != index(p_j[d], d) >> l) {
                return true;
            }
        }
        return false;
    }
};

inline constexpr double grid_margin = 1.0 / 65536;

[[nodiscard]] double grid_side(double const eps, std::size_t const n_dim) noexcept {
    return eps / std::sqrt(static_cast<double>(n_dim)) * (1 - grid_margin);
}

inline constexpr std::size_t max_level = 31;

bool grid_fits(bounds_data const &bounds, double const eps) noexcept {
    h_vec<float> const v_min = bounds.v_min, v_max = bounds.v_max;
    double const side = grid_side(eps, v_min.size());
    for (std::size_t d = 0; d < v_min.size(); ++d) {
        if (!((static_cast<double>(v_max[d]) - static_cast<double>(v_min[d])) / side < 2147483648.0)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::size_t levels_of(grid_view const grid, float const *const p_max) noexcept {
    std::size_t n_level = 0;
    for (std::size_t d = 0; d < grid.n_dim; ++d) {
        while (grid.index(p_max[d], d) >> n_level != 0) {
            ++n_level;
        }
    }
    return n_level;
}

struct orth_tree {
    d_vec<float> v_min, v_max;
    d_vec<std::uint32_t> v_first, v_child, v_bottom, v_cell;
    d_vec<std::uint32_t> v_id;
    s_vec<std::size_t> v_level;
    std::size_t n_level = 0;
};

struct tree_view {
    float const *p_min, *p_max;
    std::uint32_t const *p_first, *p_child, *p_bottom, *p_cell;
    std::size_t n_coord, n_dim, n_leaf, top, n_top;

    [[nodiscard]] MAGMA_FN std::size_t size(std::size_t const g) const noexcept {
        return p_first[g + 1] - p_first[g];
    }

    [[nodiscard]] MAGMA_FN bool in_dense_cell(std::size_t const i, std::size_t const mu) const noexcept {
        return size(p_cell[i]) >= mu;
    }
};

[[nodiscard]] tree_view view_of(orth_tree const &tree, std::size_t const n_dim) noexcept {
    bool const empty = tree.v_level.size() == 1;
    std::size_t const top = tree.v_level[tree.n_level];
    return {raw_ptr(tree.v_min), raw_ptr(tree.v_max), raw_ptr(tree.v_first), raw_ptr(tree.v_child),
            raw_ptr(tree.v_bottom), raw_ptr(tree.v_cell), tree.v_id.size(), n_dim,
            empty ? 0 : tree.v_level[1] - 1, top, empty ? 0 : tree.v_level[tree.n_level + 1] - top - 1};
}

template <typename T>
[[nodiscard]] MAGMA_FN std::size_t last_at_most(T const *const p_sorted, std::size_t const n,
        std::type_identity_t<T> const x) noexcept {
    std::size_t low = 0, high = n;
    while (high - low > 1) {
        std::size_t const mid = low + (high - low) / 2;
        if (p_sorted[mid] <= x) {
            low = mid;
        } else {
            high = mid;
        }
    }
    return low;
}

std::size_t to_offsets(d_vec<std::size_t> &v_offset) noexcept {
    std::size_t const n = v_offset.size(), sum = par::reduce(v_offset, 0, n, std::size_t{0});
    par::exclusive_scan(v_offset, 0, n, v_offset, 0, std::size_t{0});
    return sum;
}

template <typename F>
d_vec<std::uint32_t> indices_where(std::size_t const n, F const &keep) noexcept {
    d_vec<std::uint32_t> v_index(n), v_kept(n);
    par::iota(v_index, 0, n, 0);
    par::copy_if(v_index, 0, n, v_kept, 0, keep);
    return v_kept;
}

template <typename T>
void sort_distinct(d_vec<T> &v) noexcept {
    par::sort(v, 0, v.size(), [] MAGMA_FN (T const a, T const b) { return a < b; });
    par::unique(v, 0, v.size());
}

d_vec<std::uint32_t> build_tree(magmaData &data, bounds_data const &bounds, double const eps,
        d_vec<std::uint32_t> const &v_gid, orth_tree &tree) noexcept {
    std::size_t const n_dim = data.n_dim, n_coord = data.n_coord;
    grid_view const grid{raw_ptr(bounds.v_min), grid_side(eps, n_dim), n_dim};
    tree.v_id.resize(n_coord);
    par::iota(tree.v_id, 0, n_coord, 0);
    tree.v_level.assign(1, 0);
    tree.n_level = 0;
    if (n_coord == 0) {
        return {};
    }
    h_vec<float> const v_min = bounds.v_min, v_max = bounds.v_max;
    tree.n_level = levels_of({&v_min[0], grid.side, n_dim}, &v_max[0]);
    std::size_t const n_level = tree.n_level, n_bit = n_level * n_dim;
    float const *p_coord = raw_ptr(data.v_coord);
    std::uint32_t const *const p_id = raw_ptr(tree.v_id);
    d_vec<std::uint64_t> v_key(n_coord);
    std::uint64_t *const p_key = raw_ptr(v_key);
    for (std::size_t low = 0; low < n_bit; low += 64) {
        par::for_each(0, n_coord, [=] MAGMA_FN (std::size_t const i) {
            std::uint64_t key = 0;
            for (std::size_t d = 0; d < n_dim; ++d) {
                std::uint64_t const index = grid.index(p_coord[p_id[i] * n_dim + d], d);
                for (std::size_t l = (low + n_dim - 1 - d) / n_dim; l < n_level && l * n_dim + d < low + 64; ++l) {
                    key |= (index >> l & 1) << (l * n_dim + d - low);
                }
            }
            p_key[i] = key;
        });
        par::sort_by_key(v_key, tree.v_id, 0, n_coord);
    }
    par::reorder_coordinates(data.v_coord, tree.v_id, n_dim);
    p_coord = raw_ptr(data.v_coord);
    d_vec<std::uint32_t> v_place(std::move(tree.v_id));
    tree.v_id.resize(n_coord);
    std::uint32_t const *const p_gid = raw_ptr(v_gid);
    par::transform(v_place, 0, n_coord, tree.v_id, 0, [=] MAGMA_FN (std::uint32_t const i) { return p_gid[i]; });

    d_vec<std::uint32_t> v_below(n_coord), v_node;
    par::iota(v_below, 0, n_coord, 0);
    tree.v_first.clear();
    for (std::size_t l = 0; l <= n_level; ++l) {
        v_node.resize(v_below.size());
        par::copy_if(v_below, 0, v_below.size(), v_node, 0, [=] MAGMA_FN (std::uint32_t const i) {
            return i == 0 || grid.differ(p_coord + i * n_dim, p_coord + (i - 1) * n_dim, l);
        });
        std::size_t const begin = tree.v_level[l], n_node = v_node.size();
        tree.v_first.resize(begin + n_node + 1);
        par::copy(v_node, 0, n_node, tree.v_first, begin);
        par::fill(tree.v_first, begin + n_node, begin + n_node + 1, static_cast<std::uint32_t>(n_coord));
        tree.v_level.push_back(begin + n_node + 1);
        std::swap(v_below, v_node);
    }
    std::size_t const n_node = tree.v_level.back(), n_leaf = tree.v_level[1] - 1;
    tree.v_child.resize(n_node);
    tree.v_bottom.resize(n_node);
    tree.v_cell.resize(n_coord);
    tree.v_min.resize(n_node * n_dim);
    tree.v_max.resize(n_node * n_dim);
    par::fill(tree.v_min, 0, n_node * n_dim, std::numeric_limits<float>::max());
    par::fill(tree.v_max, 0, n_node * n_dim, std::numeric_limits<float>::lowest());
    par::iota(tree.v_bottom, 0, n_node, 0);
    std::uint32_t const *const p_first = raw_ptr(tree.v_first);
    std::uint32_t *const p_child = raw_ptr(tree.v_child);
    std::uint32_t *const p_bottom = raw_ptr(tree.v_bottom);
    std::uint32_t *const p_cell = raw_ptr(tree.v_cell);
    float *const p_min = raw_ptr(tree.v_min);
    float *const p_max = raw_ptr(tree.v_max);
    par::for_each(0, n_coord, [=] MAGMA_FN (std::size_t const i) {
        p_cell[i] = static_cast<std::uint32_t>(last_at_most(p_first, n_leaf, i));
    });
    par::for_each(0, n_coord * n_dim, [=] MAGMA_FN (std::size_t const x) {
        std::size_t const bound = p_cell[x / n_dim] * n_dim + x % n_dim;
        par::atomic_min(&p_min[bound], p_coord[x]);
        par::atomic_max(&p_max[bound], p_coord[x]);
    });
    for (std::size_t l = 1; l <= n_level; ++l) {
        std::size_t const below = tree.v_level[l - 1], begin = tree.v_level[l], end = tree.v_level[l + 1];
        par::for_each(begin, end, [=] MAGMA_FN (std::size_t const g) {
            p_child[g] = static_cast<std::uint32_t>(p_first[g] == n_coord ? begin - 1
                    : below + last_at_most(p_first + below, begin - 1 - below, p_first[g]));
        });
        par::for_each(begin, end - 1, [=] MAGMA_FN (std::size_t const g) {
            for (std::size_t c = p_child[g]; c < p_child[g + 1]; ++c) {
                for (std::size_t d = 0; d < n_dim; ++d) {
                    p_min[g * n_dim + d] = std::min(p_min[g * n_dim + d], p_min[c * n_dim + d]);
                    p_max[g * n_dim + d] = std::max(p_max[g * n_dim + d], p_max[c * n_dim + d]);
                }
            }
            if (p_child[g + 1] - p_child[g] == 1) {
                p_bottom[g] = p_bottom[p_child[g]];
            }
        });
    }
    return v_place;
}

std::size_t round_size(double const mean_reach, std::size_t const n_dim) noexcept {
    if (mean_reach == 0) {
        return 0;
    }
    double const floats_per_pick = mean_reach * static_cast<double>(n_dim);
    auto const free = static_cast<double>(par::free_bytes(magmaMPI::ranks_sharing_memory()));
    double const most = 16.0 * (1ull << 30), max_pairs = (free > 0 ? std::min(most, free / 2) : most) / 13.0;
    double const n_pick = std::min(std::ceil(2.0 * static_cast<double>(par::floats_per_ms()) / floats_per_pick),
                                   std::floor(max_pairs / mean_reach));
    return static_cast<std::size_t>(std::max(1.0, n_pick));
}

std::size_t tile_size(std::size_t const n_pair, std::size_t const n_dim) noexcept {
    std::size_t constexpr tiles_per_thread = 4, min_coord = 512, max_tile = 65535;
    std::size_t const n_tile = tiles_per_thread * par::concurrency();
    std::size_t const min_tile = (min_coord + n_dim - 1) / n_dim;
    return std::min(max_tile, std::max(min_tile, (n_pair + n_tile - 1) / n_tile));
}

[[nodiscard]] MAGMA_FN std::uint32_t random_key(std::uint64_t const x, std::uint64_t const seed) noexcept {
    std::uint64_t z = seed + (x + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<std::uint32_t>((z ^ (z >> 31)) >> 32);
}

struct pick_data {
    d_vec<std::uint32_t> v_order, v_pick;
    std::size_t cursor = 0;
    double eligible_share = 1;
    int tier = 0;
};

void shuffle_points(magmaData const &data, orth_tree const &tree, std::uint64_t const seed,
        pick_data &pick) noexcept {
    std::size_t const n_coord = tree.v_id.size();
    d_vec<std::uint64_t> v_key(n_coord);
    tree_view const nodes = view_of(tree, data.n_dim);
    std::uint32_t const *const p_id = raw_ptr(tree.v_id);
    std::uint64_t *const p_key = raw_ptr(v_key);
    pick.v_order.resize(n_coord);
    par::iota(pick.v_order, 0, n_coord, 0);
    par::for_each(0, n_coord, [=] MAGMA_FN (std::size_t const i) {
        p_key[i] = std::uint64_t{nodes.p_cell[i]} << 32 | random_key(p_id[i], seed);
    });
    par::sort_by_key(v_key, pick.v_order, 0, n_coord);
    std::uint32_t const *const p_order = raw_ptr(pick.v_order);
    par::for_each(0, n_coord, [=] MAGMA_FN (std::size_t const k) {
        std::size_t const first = nodes.p_first[nodes.p_cell[p_order[k]]];
        p_key[k] = static_cast<std::uint64_t>(k - first) << 32 | random_key(p_id[first], ~seed);
    });
    par::sort_by_key(v_key, pick.v_order, 0, n_coord);
    pick.cursor = 0;
    pick.eligible_share = 1;
}

void pick_points(dbc_data const &dbc, std::size_t const n_pick, pick_data &pick) noexcept {
    std::size_t const n_coord = pick.v_order.size();
    point_state const *const p_state = raw_ptr(dbc.v_point_state);
    point_type const *const p_type = raw_ptr(dbc.v_point_type);
    int const tier = pick.tier;
    auto const is_eligible = [=] MAGMA_FN (std::uint32_t const i) {
        return p_state[i] == point_state::Undefined || p_state[i] == point_state::Needed ||
               (p_state[i] == point_state::Active && (tier == 2 || (tier == 1 && p_type[i] == point_type::Unknown)));
    };
    pick.v_pick.clear();
    if (n_pick == 0) {
        return;
    }
    for (std::size_t n_seen = 0; pick.v_pick.empty() && n_seen < n_coord;) {
        if (pick.cursor == n_coord) {
            pick.cursor = 0;
        }
        std::size_t window = std::min(n_coord - pick.cursor,
                static_cast<std::size_t>(std::ceil(static_cast<double>(n_pick) / pick.eligible_share)));
        pick.v_pick.resize(window);
        par::copy_if(pick.v_order, pick.cursor, pick.cursor + window, pick.v_pick, 0, is_eligible);
        if (pick.v_pick.size() > 2 * n_pick) {
            window = std::max<std::size_t>(1, window * n_pick / pick.v_pick.size());
            pick.v_pick.resize(window);
            par::copy_if(pick.v_order, pick.cursor, pick.cursor + window, pick.v_pick, 0, is_eligible);
        }
        pick.eligible_share = static_cast<double>(std::max<std::size_t>(pick.v_pick.size(), 1))
                / static_cast<double>(window);
        pick.cursor += window;
        n_seen += window;
    }
    if (pick.v_pick.empty() && pick.tier < 2) {
        ++pick.tier;
        pick_points(dbc, n_pick, pick);
    }
}

struct halo_data {
    exchange_plan plan;
    d_vec<std::uint32_t> v_point;
};

std::size_t plan_halos(magmaMPI const &mpi, points_view const points, bounds_data const &bounds, double const eps,
        halo_data &halo) noexcept {
    std::size_t const n_coord = points.n_coord, n_dim = points.n_dim;
    auto const n_nodes = static_cast<std::size_t>(mpi.n_nodes), rank = static_cast<std::size_t>(mpi.rank);
    dist_t const eps_sq = squared(eps);
    float const *const p_min = raw_ptr(bounds.v_rank_min);
    float const *const p_max = raw_ptr(bounds.v_rank_max);
    d_vec<std::size_t> v_offset(n_coord);
    std::size_t *const p_offset = raw_ptr(v_offset);
    par::for_each(0, n_coord, [=] MAGMA_FN (std::size_t const i) {
        std::size_t n = 0;
        for (std::size_t r = 0; r < n_nodes; ++r) {
            n += r != rank && points.box_dist_sq(i, p_min + r * n_dim, p_max + r * n_dim) <= eps_sq;
        }
        p_offset[i] = n;
    });
    std::size_t const n_item = to_offsets(v_offset);
    d_vec<int> v_dest(n_item);
    d_vec<std::uint32_t> v_point(n_item);
    int *const p_dest = raw_ptr(v_dest);
    std::uint32_t *const p_point = raw_ptr(v_point);
    par::for_each(0, n_coord, [=] MAGMA_FN (std::size_t const i) {
        std::size_t k = p_offset[i];
        for (std::size_t r = 0; r < n_nodes; ++r) {
            if (r != rank && points.box_dist_sq(i, p_min + r * n_dim, p_max + r * n_dim) <= eps_sq) {
                p_dest[k] = static_cast<int>(r);
                p_point[k++] = static_cast<std::uint32_t>(i);
            }
        }
    });
    halo.plan = plan_exchange(mpi, v_dest);
    par::transform(halo.plan.v_order, 0, n_item, halo.plan.v_order, 0,
            [=] MAGMA_FN (std::uint32_t const k) { return p_point[k]; });
    return static_cast<std::size_t>(halo.plan.v_recv_offset.back() + halo.plan.v_recv_size.back());
}

[[nodiscard]] double most_nodes(bounds_data const &bounds, double const eps, std::size_t const rank,
        std::size_t const n_dim, std::size_t const n) noexcept {
    if (n == 0) {
        return 0;
    }
    h_vec<float> const v_min = bounds.v_min, v_max = bounds.v_max;
    h_vec<float> const v_rank_min = bounds.v_rank_min, v_rank_max = bounds.v_rank_max;
    grid_view const grid{&v_min[0], grid_side(eps, n_dim), n_dim};
    std::size_t const n_level = levels_of(grid, &v_max[0]);
    double n_node = 0;
    for (std::size_t l = 0; l <= n_level; ++l) {
        double n_cube = 1;
        for (std::size_t d = 0; d < n_dim; ++d) {
            double const low = std::max(static_cast<double>(v_rank_min[rank * n_dim + d]) - eps,
                                        static_cast<double>(v_min[d]));
            double const high = std::min(static_cast<double>(v_rank_max[rank * n_dim + d]) + eps,
                                         static_cast<double>(v_max[d]));
            if (low <= high) {
                n_cube *= static_cast<double>((grid.index(high, d) >> l) - (grid.index(low, d) >> l) + 1);
            }
        }
        n_node += std::min(static_cast<double>(n), n_cube) + 1;
    }
    return n_node;
}

bool halos_fit(magmaMPI const &mpi, std::size_t const n_point, double const n_node, std::size_t const n_dim,
        std::size_t const free_bytes) noexcept {
    double const bytes = static_cast<double>(n_point) * static_cast<double>(8 * n_dim + 64)
            + n_node * static_cast<double>(8 * n_dim + 12);
    return mpi.allReduce(bytes <= static_cast<double>(free_bytes) / 2 ? 1 : 0, magmaMPI::Op::min) == 1;
}

void add_halos(magmaMPI const &mpi, halo_data const &halo, magmaData &data, d_vec<std::uint32_t> &v_gid) noexcept {
    std::size_t const n_own = data.n_coord, n_dim = data.n_dim;
    d_vec<float> const v_coord = exchange(mpi, halo.plan, data.v_coord, n_dim);
    d_vec<std::uint32_t> const v_id = exchange(mpi, halo.plan, v_gid, 1);
    std::size_t const n_halo = v_id.size();
    data.v_coord.resize((n_own + n_halo) * n_dim);
    par::copy(v_coord, 0, n_halo * n_dim, data.v_coord, n_own * n_dim);
    v_gid.resize(n_own + n_halo);
    par::copy(v_id, 0, n_halo, v_gid, n_own);
    data.n_coord = n_own + n_halo;
}

void place_halos(d_vec<std::uint32_t> const &v_place, std::size_t const n_own, halo_data &halo,
        d_vec<point_state> &v_point_state) noexcept {
    std::size_t const n = v_place.size();
    d_vec<std::uint32_t> v_at(n);
    std::uint32_t const *const p_place = raw_ptr(v_place);
    std::uint32_t *const p_at = raw_ptr(v_at);
    point_state *const p_state = raw_ptr(v_point_state);
    par::for_each(0, n, [=] MAGMA_FN (std::size_t const i) {
        p_at[p_place[i]] = static_cast<std::uint32_t>(i);
        if (p_place[i] >= n_own) {
            p_state[i] = point_state::Halo;
        }
    });
    halo.v_point.resize(n - n_own);
    par::copy(v_at, n_own, n, halo.v_point, 0);
    par::transform(halo.plan.v_order, 0, halo.plan.v_order.size(), halo.plan.v_order, 0,
            [=] MAGMA_FN (std::uint32_t const i) { return p_at[i]; });
}

struct band_data {
    d_vec<std::size_t> v_offset;
    d_vec<std::uint8_t> v_band;
    d_vec<std::uint32_t> v_pick_count;
    std::size_t n_pair = 0;
};

enum class radius : unsigned { eps_2 = 1, eps = 2, eps_half = 3 };

[[nodiscard]] MAGMA_FN std::uint32_t count_within(std::uint32_t const *const p_count, std::size_t const j,
        radius const r) noexcept {
    std::uint32_t n = 0;
    for (unsigned band = static_cast<unsigned>(r); band < 4; ++band) {
        n += p_count[3 * j + band - 1];
    }
    return n;
}

template <typename F>
MAGMA_FN void for_each_run(std::size_t const t, std::size_t const tile, std::size_t const n_pair,
        std::size_t const *const p_offset, std::size_t const n_range, F const &f) noexcept {
    std::size_t k = t * tile;
    std::size_t const k_end = std::min(k + tile, n_pair);
    for (std::size_t r = last_at_most(p_offset, n_range, k); k < k_end; ++r) {
        std::size_t const run_end = std::min(k_end, r + 1 < n_range ? p_offset[r + 1] : n_pair);
        f(r, k, run_end);
        k = run_end;
    }
}

struct band_limits {
    dist_t eps_2_sq, eps_sq, eps_half_sq;
    unsigned lowest, highest;

    [[nodiscard]] MAGMA_FN unsigned band(dist_t const d) const noexcept {
        return static_cast<unsigned>(d <= eps_2_sq) + static_cast<unsigned>(d <= eps_sq) +
               static_cast<unsigned>(d <= eps_half_sq);
    }
};

[[nodiscard]] band_limits limits_of(double const eps, unsigned const lowest, unsigned const highest) noexcept {
    return {squared(2 * eps), squared(eps), squared(eps / 2), lowest, highest};
}

inline constexpr std::uint8_t unknown_band = 255;

struct range_data {
    d_vec<std::uint32_t> v_pick, v_begin, v_size;
    d_vec<std::uint8_t> v_band;
    std::size_t n_range = 0;
};

inline constexpr std::size_t range_block = 16;

enum class step { down, next, stop };

template <typename F>
MAGMA_FN void walk(tree_view const tree, F const &at) noexcept {
    std::uint32_t node[max_level + 1], end[max_level + 1];
    std::size_t depth = 0;
    node[0] = static_cast<std::uint32_t>(tree.top);
    end[0] = static_cast<std::uint32_t>(tree.top + tree.n_top);
    while (node[0] != end[0]) {
        std::size_t const g = tree.p_bottom[node[depth]];
        step const after = at(g);
        if (after == step::stop) {
            return;
        }
        if (after == step::down) {
            ++depth;
            node[depth] = tree.p_child[g];
            end[depth] = tree.p_child[g + 1];
            continue;
        }
        while (++node[depth] == end[depth] && depth > 0) {
            --depth;
        }
    }
}

inline constexpr std::uint32_t no_cell = std::numeric_limits<std::uint32_t>::max();
template <typename F>
MAGMA_FN void for_each_range(tree_view const tree, points_view const picks, std::size_t const p,
        std::uint32_t const own, band_limits const limits, F const &f) noexcept {
    walk(tree, [&](std::size_t const g) {
        float const *const p_min = tree.p_min + g * tree.n_dim, *const p_max = tree.p_max + g * tree.n_dim;
        unsigned const highest = limits.band(picks.box_dist_sq(p, p_min, p_max));
        unsigned const lowest = highest < limits.lowest ? highest
                : limits.band(picks.box_far_dist_sq(p, p_min, p_max));
        bool const kept = highest >= limits.lowest && lowest <= limits.highest;
        bool const settled = lowest == highest || g == own;
        if (kept && !settled && g >= tree.n_leaf) {
            return step::down;
        }
        if (kept) {
            f(tree.p_first[g], tree.size(g), settled ? lowest : unknown_band);
        }
        return step::next;
    });
}

[[nodiscard]] MAGMA_FN dist_t boxes_dist_sq(float const *const a_min, float const *const a_max,
        float const *const b_min, float const *const b_max, std::size_t const n_dim, bool const far) noexcept {
    dist_t sum = 0;
    for (std::size_t d = 0; d < n_dim; ++d) {
        dist_t const above = static_cast<dist_t>(a_max[d]) - static_cast<dist_t>(b_min[d]);
        dist_t const below = static_cast<dist_t>(b_max[d]) - static_cast<dist_t>(a_min[d]);
        dist_t const diff = far ? (above > below ? above : below) : above < 0 ? above : below < 0 ? below : 0;
        sum += diff * diff;
    }
    return sum;
}

template <typename F>
MAGMA_FN void for_each_range_near(tree_view const tree, float const *const p_min, float const *const p_max,
        dist_t const eps_sq, F const &f) noexcept {
    walk(tree, [&](std::size_t const g) {
        float const *const n_min = tree.p_min + g * tree.n_dim, *const n_max = tree.p_max + g * tree.n_dim;
        if (boxes_dist_sq(p_min, p_max, n_min, n_max, tree.n_dim, false) > eps_sq) {
            return step::next;
        }
        if (g >= tree.n_leaf && boxes_dist_sq(p_min, p_max, n_min, n_max, tree.n_dim, true) > eps_sq) {
            return step::down;
        }
        return f(tree.p_first[g], tree.p_first[g + 1]) ? step::next : step::stop;
    });
}

void find_ranges(orth_tree const &tree, points_view const picks, bool const own, d_vec<std::uint32_t> const &v_pick,
        d_vec<std::uint8_t> const *const v_wanted, band_limits const limits, range_data &ranges) noexcept {
    std::size_t const n_pick = v_pick.size();
    tree_view const nodes = view_of(tree, picks.n_dim);
    std::uint32_t const *const p_pick = raw_ptr(v_pick);
    std::uint8_t const *const p_wanted = v_wanted != nullptr ? raw_ptr(*v_wanted) : nullptr;
    d_vec<std::size_t> v_taken(1);
    std::size_t *const p_taken = raw_ptr(v_taken);
    for (bool fits = false; !fits;) {
        std::size_t const n_room = ranges.v_pick.size();
        std::uint32_t *const p_range_pick = raw_ptr(ranges.v_pick);
        std::uint32_t *const p_begin = raw_ptr(ranges.v_begin);
        std::uint32_t *const p_size = raw_ptr(ranges.v_size);
        std::uint8_t *const p_band = raw_ptr(ranges.v_band);
        par::fill(v_taken, 0, 1, std::size_t{0});
        par::for_each(0, n_pick, [=] MAGMA_FN (std::size_t const j) {
            if (nodes.n_coord == 0 || (p_wanted != nullptr && p_wanted[j] == 0)) {
                return;
            }
            std::uint32_t begins[range_block], sizes[range_block];
            std::uint8_t band_of[range_block];
            std::size_t n = 0;
            auto const write = [&]() {
                std::size_t const r = par::atomic_add(p_taken, n);
                for (std::size_t k = 0; k < n && r + n <= n_room; ++k) {
                    p_range_pick[r + k] = static_cast<std::uint32_t>(j);
                    p_begin[r + k] = begins[k];
                    p_size[r + k] = sizes[k];
                    p_band[r + k] = band_of[k];
                }
                n = 0;
            };
            for_each_range(nodes, picks, p_pick[j], own ? nodes.p_cell[p_pick[j]] : no_cell, limits,
                    [&](std::size_t const begin, std::size_t const size, unsigned const band) {
                        begins[n] = static_cast<std::uint32_t>(begin);
                        sizes[n] = static_cast<std::uint32_t>(size);
                        band_of[n] = static_cast<std::uint8_t>(band);
                        if (++n == range_block) {
                            write();
                        }
                    });
            if (n > 0) {
                write();
            }
        });
        ranges.n_range = par::reduce(v_taken, 0, 1, std::size_t{0});
        fits = ranges.n_range <= n_room;
        if (!fits) {
            std::size_t const n_longer = ranges.n_range + ranges.n_range / 4;
            ranges = range_data();
            for (d_vec<std::uint32_t> *const v : {&ranges.v_pick, &ranges.v_begin, &ranges.v_size}) {
                v->resize(n_longer);
            }
            ranges.v_band.resize(n_longer);
        }
    }
}

inline constexpr std::size_t n_reach_sample = 2048;
double mean_reach(orth_tree const &tree, points_view const points, band_limits const limits) noexcept {
    std::size_t const n_coord = points.n_coord;
    if (n_coord == 0) {
        return 0;
    }
    std::size_t const stride = std::max<std::size_t>(1, n_coord / n_reach_sample);
    std::size_t const n_sample = (n_coord + stride - 1) / stride;
    d_vec<std::uint32_t> v_sample(n_sample);
    std::uint32_t *const p_sample = raw_ptr(v_sample);
    par::for_each(0, n_sample, [=] MAGMA_FN (std::size_t const s) {
        p_sample[s] = static_cast<std::uint32_t>(s * stride);
    });
    range_data ranges;
    find_ranges(tree, points, true, v_sample, nullptr, limits, ranges);
    return static_cast<double>(par::reduce(ranges.v_size, 0, ranges.n_range, std::uint64_t{0}))
            / static_cast<double>(n_sample);
}

void calculate_bands(points_view const points, points_view const picks, d_vec<std::uint32_t> const &v_pick,
        range_data const &ranges, band_limits const limits, band_data &bands) noexcept {
    std::size_t const n_pick = v_pick.size(), n_range = ranges.n_range;
    bands.v_offset.resize(n_range);
    par::transform(ranges.v_size, 0, n_range, bands.v_offset, 0,
            [] MAGMA_FN (std::uint32_t const size) -> std::size_t { return size; });
    std::size_t const n_pair = to_offsets(bands.v_offset);
    bands.n_pair = n_pair;
    if (bands.v_band.size() < n_pair) {
        bands.v_band.resize(n_pair);
    }
    bands.v_pick_count.resize(3 * n_pick);
    par::fill(bands.v_pick_count, 0, 3 * n_pick, std::uint32_t{0});

    std::size_t const tile = tile_size(n_pair, points.n_dim);
    std::size_t const n_tile = (n_pair + tile - 1) / tile;
    std::uint32_t const *const p_pick = raw_ptr(v_pick);
    std::uint32_t const *const p_range_pick = raw_ptr(ranges.v_pick);
    std::uint32_t const *const p_begin = raw_ptr(ranges.v_begin);
    std::uint8_t const *const p_range_band = raw_ptr(ranges.v_band);
    std::size_t const *const p_offset = raw_ptr(bands.v_offset);
    std::uint8_t *const p_band = raw_ptr(bands.v_band);
    std::uint32_t *const p_count = raw_ptr(bands.v_pick_count);
    par::for_each(0, n_tile, [=] MAGMA_FN (std::size_t const t) {
        for_each_run(t, tile, n_pair, p_offset, n_range, [&](std::size_t const r, std::size_t k,
                std::size_t const k_end) {
            std::size_t const j = p_range_pick[r];
            std::uint32_t const p = p_pick[j];
            std::size_t i = p_begin[r] + (k - p_offset[r]);
            std::uint64_t counts = 0;
            if (p_range_band[r] != unknown_band) {
                counts = static_cast<std::uint64_t>(k_end - k) << (16 * p_range_band[r]);
                for (; k < k_end; ++k) {
                    p_band[k] = p_range_band[r];
                }
            }
            for (; k < k_end; ++k, ++i) {
                unsigned band = limits.band(picks.dist_sq(p, points.point(i)));
                if (band < limits.lowest || band > limits.highest) {
                    band = 0;
                }
                p_band[k] = static_cast<std::uint8_t>(band);
                counts += std::uint64_t{1} << (16 * band);
            }
            for (unsigned band = 1; band < 4; ++band) {
                auto const n_band = static_cast<std::uint32_t>((counts >> (16 * band)) & 0xffff);
                if (n_band > 0) {
                    par::atomic_add(&p_count[3 * j + band - 1], n_band);
                }
            }
        });
    });
}

enum class shared_rule : std::uint8_t {
    border,
    core,
    dense
};

[[nodiscard]] MAGMA_FN bool is_core(shared_rule const rule) noexcept {
    return rule == shared_rule::core || rule == shared_rule::dense;
}

[[nodiscard]] MAGMA_FN shared_rule rule_of(std::uint32_t const *const p_total, std::size_t const i,
        std::size_t const mu) noexcept {
    if (count_within(p_total, i, radius::eps) < mu) {
        return shared_rule::border;
    }
    return count_within(p_total, i, radius::eps_half) >= mu ? shared_rule::dense : shared_rule::core;
}

struct shared_pair {
    std::uint32_t shared, point;
    std::uint8_t band;
};

struct shared_data {
    d_vec<float> v_coord;
    d_vec<std::uint32_t> v_point, v_count;
    d_vec<shared_rule> v_rule;
    d_vec<std::uint8_t> v_made;
    d_vec<shared_pair> v_pair;
    d_vec<std::size_t> v_cluster;
    std::size_t n_point = 0;
    d_vec<std::uint8_t> v_wanted;
    range_data ranges;
    band_data bands;
};

template <typename T>
std::size_t gather_blocks(magmaMPI const &mpi, d_vec<T> const &v_own, std::size_t const unit, d_vec<T> &v_all,
        s_vec<std::size_t> &v_n, s_vec<std::size_t> &v_offset) noexcept {
    auto const n_nodes = static_cast<std::size_t>(mpi.n_nodes), rank = static_cast<std::size_t>(mpi.rank);
    d_vec<int> v_count(n_nodes, 0);
    par::fill(v_count, rank, rank + 1, static_cast<int>(v_own.size() / unit));
    mpi.allGather(v_count);
    h_vec<int> const h_count = v_count;
    s_vec<int> v_size(n_nodes), v_start(n_nodes);
    v_n.resize(n_nodes);
    v_offset.resize(n_nodes);
    std::size_t n_item = 0;
    for (std::size_t r = 0; r < n_nodes; ++r) {
        v_n[r] = static_cast<std::size_t>(h_count[r]);
        v_offset[r] = n_item;
        n_item += v_n[r];
        v_size[r] = static_cast<int>(v_n[r] * unit);
        v_start[r] = static_cast<int>(v_offset[r] * unit);
    }
    v_all.resize(n_item * unit);
    par::copy(v_own, 0, v_own.size(), v_all, v_offset[rank] * unit);
    if (n_item > 0) {
        mpi.allGatherv(v_all, v_size, v_start);
    }
    return n_item;
}

template <typename T>
d_vec<T> distinct_of_all(magmaMPI const &mpi, d_vec<T> &v_own) noexcept {
    sort_distinct(v_own);
    d_vec<T> v_all;
    s_vec<std::size_t> v_n, v_offset;
    gather_blocks(mpi, v_own, 1, v_all, v_n, v_offset);
    sort_distinct(v_all);
    return v_all;
}

void share_selected(magmaData const &data, pick_data const &pick, band_data const &bands,
        d_vec<point_state> &v_point_state, shared_data &shared) noexcept {
    std::size_t const n_pick = pick.v_pick.size(), n_dim = data.n_dim;
    std::uint32_t const *const p_pick = raw_ptr(pick.v_pick);
    point_state *const p_state = raw_ptr(v_point_state);
    par::for_each(0, n_pick, [=] MAGMA_FN (std::size_t const j) { p_state[p_pick[j]] = point_state::Selected; });
    shared.n_point = n_pick;
    shared.v_coord.resize(n_pick * n_dim);
    float const *const p_coord = raw_ptr(data.v_coord);
    float *const p_shared_coord = raw_ptr(shared.v_coord);
    par::for_each(0, n_pick * n_dim, [=] MAGMA_FN (std::size_t const k) {
        p_shared_coord[k] = p_coord[p_pick[k / n_dim] * n_dim + k % n_dim];
    });
    shared.v_point.resize(n_pick);
    par::iota(shared.v_point, 0, n_pick, 0);
    shared.v_count.resize(3 * n_pick);
    par::copy(bands.v_pick_count, 0, 3 * n_pick, shared.v_count, 0);
}

void find_shared_ranges(orth_tree const &tree, std::size_t const n_dim, band_limits const limits, std::size_t const mu,
        shared_data &shared) noexcept {
    shared.v_wanted.resize(shared.n_point);
    std::uint8_t *const p_wanted = raw_ptr(shared.v_wanted);
    std::uint32_t const *const p_count = raw_ptr(shared.v_count);
    par::for_each(0, shared.n_point, [=] MAGMA_FN (std::size_t const i) {
        p_wanted[i] = count_within(p_count, i, radius::eps) >= mu;
    });
    find_ranges(tree, points_view{raw_ptr(shared.v_coord), shared.n_point, n_dim}, false, shared.v_point,
            &shared.v_wanted, limits, shared.ranges);
}

void count_shared(points_view const points, band_limits const limits, shared_data &shared) noexcept {
    calculate_bands(points, points_view{raw_ptr(shared.v_coord), shared.n_point, points.n_dim}, shared.v_point,
            shared.ranges, limits, shared.bands);
    std::uint32_t const *const p_band_count = raw_ptr(shared.bands.v_pick_count);
    std::uint32_t *const p_count = raw_ptr(shared.v_count);
    par::for_each(0, 3 * shared.n_point, [=] MAGMA_FN (std::size_t const k) {
        p_count[k] += p_band_count[k];
    });
}

struct pass_view {
    std::uint32_t const *p_begin, *p_pick;
    std::size_t const *p_offset;
    std::uint8_t const *p_band;
    std::size_t n_range, n_pair, tile, n_tile;

    template <typename F>
    MAGMA_FN void for_each_near_pair(std::size_t const u, F const &f) const noexcept {
        for_each_run(u, tile, n_pair, p_offset, n_range, [&](std::size_t const r, std::size_t k,
                std::size_t const k_end) {
            std::uint32_t const shared = p_pick[r];
            for (; k < k_end; ++k) {
                if (p_band[k] >= 1) {
                    f(shared, static_cast<std::uint32_t>(p_begin[r] + (k - p_offset[r])), p_band[k]);
                }
            }
        });
    }
};

pass_view view_of_pass(range_data const &ranges, band_data const &bands) noexcept {
    std::size_t const tile = tile_size(bands.n_pair, 1);
    return {raw_ptr(ranges.v_begin), raw_ptr(ranges.v_pick), raw_ptr(bands.v_offset), raw_ptr(bands.v_band),
            ranges.n_range, bands.n_pair, tile, (bands.n_pair + tile - 1) / tile};
}

void collect_shared_pairs(range_data const &ranges, band_data const &bands, shared_data &shared) noexcept {
    pass_view const first = view_of_pass(shared.ranges, shared.bands);
    pass_view const second = view_of_pass(ranges, bands);
    std::size_t const n_first = first.n_tile, n_tile = n_first + second.n_tile;
    d_vec<std::size_t> v_offset(n_tile);
    std::size_t *const p_offset = raw_ptr(v_offset);
    par::for_each(0, n_tile, [=] MAGMA_FN (std::size_t const u) {
        std::size_t n = 0;
        (u < n_first ? first : second).for_each_near_pair(u < n_first ? u : u - n_first,
                [&](std::uint32_t, std::uint32_t, std::uint8_t) { ++n; });
        p_offset[u] = n;
    });
    shared.v_pair.resize(to_offsets(v_offset));
    shared_pair *const p_pair = raw_ptr(shared.v_pair);
    par::for_each(0, n_tile, [=] MAGMA_FN (std::size_t const u) {
        std::size_t q = p_offset[u];
        (u < n_first ? first : second).for_each_near_pair(u < n_first ? u : u - n_first,
                [&](std::uint32_t const i, std::uint32_t const t, std::uint8_t const band) {
                    p_pair[q++] = shared_pair{i, t, band};
                });
    });
}

template <typename F>
void for_each_shared_pair(shared_data const &shared, F const f) noexcept {
    shared_pair const *const p_pair = raw_ptr(shared.v_pair);
    par::for_each(0, shared.v_pair.size(), [=] MAGMA_FN (std::size_t const k) {
        f(p_pair[k].shared, p_pair[k].point, p_pair[k].band, k);
    });
}

inline constexpr std::uint32_t vote_fresh = 1, vote_done = 2, vote_active = 3, vote_needed = 4;

inline constexpr std::size_t marked_id = std::size_t{1} << 63;

void process_shared(orth_tree const &tree, pick_data const &pick, std::size_t const mu, std::uint32_t const round,
        d_vec<std::uint32_t> &v_vote, shared_data &shared, dbc_data &dbc) noexcept {
    std::uint32_t *const p_vote = raw_ptr(v_vote);
    shared.v_rule.resize(shared.n_point);
    shared.v_made.resize(shared.n_point);
    par::fill(shared.v_made, 0, shared.n_point, std::uint8_t{0});
    std::uint8_t *const p_made = raw_ptr(shared.v_made);
    std::uint32_t const *const p_total = raw_ptr(shared.v_count);
    shared_rule *const p_rule = raw_ptr(shared.v_rule);
    par::for_each(0, shared.n_point, [=] MAGMA_FN (std::size_t const i) {
        p_rule[i] = rule_of(p_total, i, mu);
    });
    std::uint32_t const *const p_pick = raw_ptr(pick.v_pick);
    std::uint32_t const *const p_id = raw_ptr(tree.v_id);
    point_type *const p_type = raw_ptr(dbc.v_point_type);
    point_state *const p_state = raw_ptr(dbc.v_point_state);
    std::size_t *const p_cluster = raw_ptr(dbc.v_cluster_id);
    d_vec<std::size_t> v_seed(shared.n_point, NotClustered);
    std::size_t *const p_seed = raw_ptr(v_seed);
    par::for_each(0, shared.n_point, [=] MAGMA_FN (std::size_t const j) {
        if (!is_core(p_rule[j])) {
            return;
        }
        if (p_cluster[p_pick[j]] == NotClustered) {
            p_cluster[p_pick[j]] = p_id[p_pick[j]];
        }
        p_seed[j] = p_cluster[p_pick[j]];
    });
    for_each_shared_pair(shared,
            [=] MAGMA_FN (std::uint32_t const i, std::uint32_t const t, std::uint8_t const band, std::size_t) {
                if (band < 2 || !is_core(p_rule[i])) {
                    return;
                }
                if (p_rule[i] == shared_rule::dense && band == 3) {
                    p_type[t] = point_type::Core;
                }
                if (p_state[t] == point_state::Undefined) {
                    p_state[t] = point_state::Lazy;
                    p_made[i] = 1;
                    par::atomic_max(&p_vote[t], round << 3 | vote_fresh);
                }
                if (p_cluster[t] >= marked_id) {
                    par::atomic_min(&p_cluster[t], p_seed[i] | marked_id);
                    if (p_state[t] == point_state::Lazy) {
                        p_made[i] = 1;
                        par::atomic_max(&p_vote[t], round << 3 | vote_fresh);
                    }
                }
            });
    par::for_each(0, shared.n_point, [=] MAGMA_FN (std::size_t const j) {
        p_type[p_pick[j]] = is_core(p_rule[j]) ? point_type::Core : point_type::Border;
        p_state[p_pick[j]] = point_state::Done;
    });
}

d_vec<std::size_t> unite_ids(magmaMPI const &mpi, d_vec<std::uint64_t> &v_own, shared_rule const *const p_rule,
        std::size_t const n_group, std::initializer_list<d_vec<std::size_t> *> const v_relabel) noexcept {
    d_vec<std::uint64_t> const v_all = distinct_of_all(mpi, v_own);
    std::size_t const n_key = v_all.size();

    d_vec<std::size_t> v_id(n_key), v_node(n_key);
    par::transform(v_all, 0, n_key, v_id, 0, [] MAGMA_FN (std::uint64_t const key) -> std::size_t {
        return key & 0xffffffffu;
    });
    sort_distinct(v_id);
    std::size_t const n_id = v_id.size();
    std::uint64_t const *const p_all = raw_ptr(v_all);
    std::size_t const *const p_id = raw_ptr(v_id);
    std::size_t *const p_node = raw_ptr(v_node);
    par::for_each(0, n_key, [=] MAGMA_FN (std::size_t const k) {
        p_node[k] = last_at_most(p_id, n_id, p_all[k] & 0xffffffffu);
    });

    d_vec<std::size_t> v_root(n_id);
    par::iota(v_root, 0, n_id, 0);
    std::size_t *const p_root = raw_ptr(v_root);
    d_vec<std::uint8_t> v_hooked(1);
    std::uint8_t *const p_hooked = raw_ptr(v_hooked);
    bool merged = false;
    while (n_id > 1) {
        par::fill(v_hooked, 0, 1, std::uint8_t{0});
        par::for_each(1, n_key, [=] MAGMA_FN (std::size_t const k) {
            std::uint64_t const group = p_all[k] >> 32;
            if (group != p_all[k - 1] >> 32 || (p_rule != nullptr && !is_core(p_rule[group]))) {
                return;
            }
            std::size_t const a = p_root[p_node[k - 1]], b = p_root[p_node[k]];
            if (a != b) {
                par::atomic_min(&p_root[a < b ? b : a], a < b ? a : b);
                *p_hooked = 1;
            }
        });
        if (par::reduce(v_hooked, 0, 1, std::size_t{0}) == 0) {
            break;
        }
        merged = true;
        par::for_each(0, n_id, [=] MAGMA_FN (std::size_t const x) {
            while (p_root[p_root[x]] != p_root[x]) {
                p_root[x] = p_root[p_root[x]];
            }
        });
    }
    d_vec<std::size_t> v_label(n_group, NotClustered);
    std::size_t *const p_label = raw_ptr(v_label);
    par::for_each(0, n_group > 0 ? n_key : 0, [=] MAGMA_FN (std::size_t const k) {
        par::atomic_min(&p_label[p_all[k] >> 32], p_id[p_root[p_node[k]]]);
    });
    if (!merged) {
        return v_label;
    }
    d_vec<std::uint32_t> const v_united = indices_where(n_id,
            [=] MAGMA_FN (std::uint32_t const x) { return p_root[x] != x; });
    std::size_t const n_old = v_united.size();
    d_vec<std::size_t> v_old(n_old), v_new(n_old);
    std::uint32_t const *const p_united = raw_ptr(v_united);
    std::size_t *const p_old = raw_ptr(v_old);
    std::size_t *const p_new = raw_ptr(v_new);
    par::for_each(0, n_old, [=] MAGMA_FN (std::size_t const k) {
        p_old[k] = p_id[p_united[k]];
        p_new[k] = p_id[p_root[p_united[k]]];
    });
    for (d_vec<std::size_t> *const v : v_relabel) {
        std::size_t *const p_value = raw_ptr(*v);
        par::for_each(0, v->size(), [=] MAGMA_FN (std::size_t const t) {
            std::size_t const value = p_value[t];
            if (value < p_old[0] || value > p_old[n_old - 1]) {
                return;
            }
            std::size_t const x = last_at_most(p_old, n_old, value);
            if (p_old[x] == value) {
                p_value[t] = p_new[x];
            }
        });
    }
    return v_label;
}

struct key_view {
    shared_pair const *p_pair;
    point_type const *p_type;
    point_state const *p_state;
    std::size_t *p_cluster;
    std::size_t n_pair, tile;

    template <typename F>
    MAGMA_FN void for_each_key(std::size_t const u, F const &f) const noexcept {
        std::uint64_t last = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t k = u * tile; k < n_pair && k < (u + 1) * tile; ++k) {
            std::uint32_t const t = p_pair[k].point;
            std::size_t id = p_cluster[t];
            if (id != NotClustered && id >= marked_id) {
                id &= ~marked_id;
                p_cluster[t] = id;
            }
            if (p_pair[k].band < 2 || id == NotClustered || p_type[t] != point_type::Core ||
                p_state[t] == point_state::Halo) {
                continue;
            }
            std::uint64_t const key = std::uint64_t{p_pair[k].shared} << 32 | id;
            if (key != last) {
                f(key);
                last = key;
            }
        }
    }
};

void label_shared(pick_data const &pick, shared_data &shared, dbc_data &dbc) noexcept {
    std::size_t const n_pair = shared.v_pair.size(), tile = tile_size(n_pair, 1), n_tile = (n_pair + tile - 1) / tile;
    key_view const keys{raw_ptr(shared.v_pair), raw_ptr(dbc.v_point_type), raw_ptr(dbc.v_point_state),
                        raw_ptr(dbc.v_cluster_id), n_pair, tile};
    d_vec<std::size_t> v_offset(n_tile);
    std::size_t *const p_offset = raw_ptr(v_offset);
    par::for_each(0, n_tile, [=] MAGMA_FN (std::size_t const u) {
        std::size_t n = 0;
        keys.for_each_key(u, [&](std::uint64_t) { ++n; });
        p_offset[u] = n;
    });
    d_vec<std::uint64_t> v_own(to_offsets(v_offset));
    std::uint64_t *const p_own = raw_ptr(v_own);
    par::for_each(0, n_tile, [=] MAGMA_FN (std::size_t const u) {
        std::size_t q = p_offset[u];
        keys.for_each_key(u, [&](std::uint64_t const key) { p_own[q++] = key; });
    });
    shared.v_cluster = unite_ids(magmaMPI::self(), v_own, raw_ptr(shared.v_rule), shared.n_point,
            {&dbc.v_cluster_id});
    std::uint32_t const *const p_pick = raw_ptr(pick.v_pick);
    std::size_t const *const p_label = raw_ptr(shared.v_cluster);
    std::size_t *const p_cluster = raw_ptr(dbc.v_cluster_id);
    par::for_each(0, shared.n_point, [=] MAGMA_FN (std::size_t const j) {
        if (p_label[j] != NotClustered) {
            p_cluster[p_pick[j]] = p_label[j];
        }
    });
}

[[nodiscard]] MAGMA_FN bool near_other_dense_cell(tree_view const nodes, points_view const points, std::size_t const t,
        dist_t const eps_sq, std::size_t const mu, point_state const *const p_state,
        std::size_t const *const p_cluster) noexcept {
    bool found = false;
    for_each_range_near(nodes, points.point(t), points.point(t), eps_sq,
            [&](std::size_t const begin, std::size_t const end) {
                for (std::size_t g = nodes.p_cell[begin]; g <= nodes.p_cell[end - 1] && !found; ++g) {
                    float const *const g_min = nodes.p_min + g * nodes.n_dim;
                    if (nodes.size(g) < mu || points.box_dist_sq(t, g_min, nodes.p_max + g * nodes.n_dim) > eps_sq) {
                        continue;
                    }
                    std::size_t a = nodes.p_first[g];
                    while (a < nodes.p_first[g + 1] && p_state[a] == point_state::Halo) {
                        ++a;
                    }
                    found = a < nodes.p_first[g + 1] && p_cluster[a] != p_cluster[t];
                }
                return !found;
            });
    return found;
}

void update_states(orth_tree const &tree, points_view const points, double const eps, std::size_t const mu,
        shared_data const &shared, std::uint32_t const round, d_vec<std::uint32_t> &v_vote, dbc_data &dbc) noexcept {
    tree_view const nodes = view_of(tree, points.n_dim);
    dist_t const eps_sq = squared(eps);
    d_vec<std::uint8_t> v_far(shared.n_point, 0);
    std::uint8_t *const p_far = raw_ptr(v_far);
    shared_rule const *const p_rule = raw_ptr(shared.v_rule);
    std::size_t const *const p_id = raw_ptr(shared.v_cluster);
    point_type const *const p_type = raw_ptr(dbc.v_point_type);
    point_state *const p_state = raw_ptr(dbc.v_point_state);
    std::size_t const *const p_cluster = raw_ptr(dbc.v_cluster_id);
    d_vec<std::uint8_t> v_mixed(shared.n_point, 0);
    std::uint8_t *const p_mixed = raw_ptr(v_mixed);
    std::uint8_t const *const p_made = raw_ptr(shared.v_made);
    for_each_shared_pair(shared,
            [=] MAGMA_FN (std::uint32_t const i, std::uint32_t const t, std::uint8_t, std::size_t) {
                if (p_cluster[t] != p_id[i] && p_type[t] != point_type::Border && p_state[t] != point_state::Halo) {
                    p_mixed[i] = 1;
                    if (is_core(p_rule[i]) && nodes.in_dense_cell(t, mu)) {
                        p_far[i] = 1;
                    }
                }
            });
    std::uint32_t *const p_vote = raw_ptr(v_vote);
    for_each_shared_pair(shared,
            [=] MAGMA_FN (std::uint32_t const i, std::uint32_t const t, std::uint8_t const band, std::size_t) {
                shared_rule const rule = p_rule[i];
                bool const other = p_cluster[t] == NotClustered || p_cluster[t] != p_id[i];
                std::uint32_t vote = 0;
                if (rule == shared_rule::border) {
                    if (band >= 2 && p_type[t] == point_type::Unknown && p_id[i] == NotClustered) {
                        vote = vote_needed;
                    }
                } else if (other && (band >= 2 || p_made[i] != 0) && p_type[t] != point_type::Border &&
                           !(band < 2 && nodes.in_dense_cell(t, mu))) {
                    vote = vote_active;
                }
                if (vote == 0 && is_core(rule) && band >= 2 && !p_mixed[i]) {
                    vote = vote_done;
                }
                if (vote != 0) {
                    par::atomic_max(&p_vote[t], round << 3 | vote);
                }
            });
    for_each_shared_pair(shared,
            [=] MAGMA_FN (std::uint32_t const i, std::uint32_t const t, std::uint8_t const band, std::size_t) {
                std::uint32_t const vote = p_vote[t] & 7;
                point_state const state = p_state[t];
                if (p_vote[t] >> 3 != round || state == point_state::Done || state == point_state::Halo) {
                    return;
                }
                if (vote < vote_done) {
                    if (vote == vote_fresh && p_far[i] != 0 && band >= 2 && state == point_state::Lazy) {
                        if (near_other_dense_cell(nodes, points, t, eps_sq, mu, p_state, p_cluster)) {
                            p_state[t] = point_state::Active;
                        }
                        par::atomic_min(&p_vote[t], round << 3);
                    }
                    return;
                }
                if (vote == vote_needed) {
                    p_state[t] = point_state::Needed;
                } else if (state != point_state::Needed) {
                    p_state[t] = vote == vote_active ? point_state::Active : point_state::Done;
                }
            });
}

void mark_noise(dbc_data &dbc) noexcept {
    std::size_t const *const p_cluster = raw_ptr(dbc.v_cluster_id);
    point_type *const p_type = raw_ptr(dbc.v_point_type);
    par::for_each(0, dbc.v_point_type.size(), [=] MAGMA_FN (std::size_t const i) {
        if (p_cluster[i] == NotClustered) {
            p_type[i] = point_type::Noise;
        }
    });
}

d_vec<std::size_t> cluster_ids(magmaMPI const &mpi, dbc_data const &dbc) noexcept {
    std::size_t const n = dbc.v_cluster_id.size();
    d_vec<std::size_t> v_own(n);
    par::copy_if(dbc.v_cluster_id, 0, n, v_own, 0, [] MAGMA_FN (std::size_t const id) { return id != NotClustered; });
    return distinct_of_all(mpi, v_own);
}

void labels_of_points(dbc_data const &dbc, d_vec<std::size_t> const &v_id, d_vec<std::int64_t> &v_cluster,
        d_vec<std::uint8_t> &v_core) noexcept {
    std::size_t const n = dbc.v_cluster_id.size(), n_id = v_id.size();
    v_cluster.resize(n);
    v_core.resize(n);
    std::size_t const *const p_cluster = raw_ptr(dbc.v_cluster_id);
    point_type const *const p_type = raw_ptr(dbc.v_point_type);
    std::size_t const *const p_id = raw_ptr(v_id);
    std::int64_t *const p_out_cluster = raw_ptr(v_cluster);
    std::uint8_t *const p_out_core = raw_ptr(v_core);
    par::for_each(0, n, [=] MAGMA_FN (std::size_t const i) {
        p_out_cluster[i] = p_cluster[i] == NotClustered
                ? -1 : static_cast<std::int64_t>(last_at_most(p_id, n_id, p_cluster[i]));
        p_out_core[i] = p_type[i] == point_type::Core ? 1 : p_type[i] == point_type::Unknown ? 2 : 0;
    });
}

struct label_counts {
    std::size_t clusters, core, undetermined, noise;
};

[[nodiscard]] std::size_t count_type(dbc_data const &dbc, point_type const type) noexcept {
    return par::count_if(dbc.v_point_type, 0, dbc.v_point_type.size(),
            [=] MAGMA_FN (point_type const t) { return t == type; });
}

label_counts count_labels(magmaMPI const &mpi, dbc_data const &dbc) noexcept {
    auto const count = [&](point_type const type) {
        return mpi.allReduce(count_type(dbc, type), magmaMPI::Op::sum);
    };
    return {cluster_ids(mpi, dbc).size(), count(point_type::Core), count(point_type::Unknown),
            count(point_type::Noise)};
}

void settle_cells(magmaData const &data, orth_tree const &tree, double const eps, std::size_t const mu,
        dbc_data &dbc) noexcept {
    std::size_t const n_dim = data.n_dim, n_coord = data.n_coord;
    if (n_coord == 0) {
        return;
    }
    tree_view const nodes = view_of(tree, n_dim);
    points_view const points = view_of(data);
    std::size_t const n_leaf = nodes.n_leaf;
    dist_t const eps_sq = squared(eps);
    point_state *const p_state = raw_ptr(dbc.v_point_state);
    d_vec<std::uint8_t> v_sparse(n_leaf);
    std::uint8_t *const p_sparse = raw_ptr(v_sparse);
    par::for_each(0, n_leaf, [=] MAGMA_FN (std::size_t const c) {
        float const *const p_min = nodes.p_min + c * n_dim, *const p_max = nodes.p_max + c * n_dim;
        std::size_t n = nodes.size(c) < mu ? 0 : mu;
        for (std::size_t t = nodes.p_first[c]; n < mu && t < nodes.p_first[c + 1]; ++t) {
            if (p_state[t] == point_state::Halo) {
                n = mu;
            }
        }
        if (n < mu) {
            for_each_range_near(nodes, p_min, p_max, eps_sq, [&](std::size_t const begin, std::size_t const end) {
                n += end - begin;
                return n < mu;
            });
        }
        p_sparse[c] = n < mu;
    });
    par::for_each(0, n_leaf, [=] MAGMA_FN (std::size_t const c) {
        if (p_sparse[c] == 0) {
            return;
        }
        float const *const p_min = nodes.p_min + c * n_dim, *const p_max = nodes.p_max + c * n_dim;
        for_each_range_near(nodes, p_min, p_max, eps_sq, [&](std::size_t const begin, std::size_t const end) {
            for (std::size_t t = begin; t < end; ++t) {
                if (p_sparse[nodes.p_cell[t]] == 0 && points.box_dist_sq(t, p_min, p_max) <= eps_sq) {
                    p_sparse[c] = 2;
                    return false;
                }
            }
            return true;
        });
    });
    std::uint32_t const *const p_id = raw_ptr(tree.v_id);
    point_type *const p_type = raw_ptr(dbc.v_point_type);
    std::size_t *const p_cluster = raw_ptr(dbc.v_cluster_id);
    par::for_each(0, n_coord, [=] MAGMA_FN (std::size_t const i) {
        std::size_t const c = nodes.p_cell[i];
        if (nodes.size(c) >= mu) {
            p_type[i] = point_type::Core;
            p_cluster[i] = p_id[nodes.p_first[c]];
        } else if (p_sparse[c] == 1) {
            p_type[i] = point_type::Border;
            p_state[i] = point_state::Done;
        }
    });
}

void print_cells(int const rank, orth_tree const &tree, dbc_data const &dbc, std::size_t const n_link) noexcept {
    std::printf("rank %d has %zu leaf cells on %zu levels: %zu points in dense cells, %zu in sparse cells of noise, "
            "%zu links between dense cells\n", rank, tree.v_level.size() == 1 ? 0 : tree.v_level[1] - 1,
            tree.n_level + 1, count_type(dbc, point_type::Core), count_type(dbc, point_type::Border), n_link);
}

double lap(std::chrono::steady_clock::time_point &start) noexcept {
    auto const before = std::exchange(start, std::chrono::steady_clock::now());
    return std::chrono::duration<double>(start - before).count();
}

struct round_stats {
    std::size_t n_round = 0, n_pick = 0, round_size = 0;
    double mean_reach = 0, step_s[8] = {};
};

void print_rounds(int const rank, round_stats const &stats) noexcept {
    double const *const s = stats.step_s;
    std::printf("rank %d ran %zu rounds of up to %zu picks (mean reach %.0f), %zu picks in all: picking %.3f s, "
            "ranges %.3f s, bands %.3f s, shared points %.3f s, pairs %.3f s, types %.3f s, labels %.3f s, "
            "states %.3f s\n", rank, stats.n_round, stats.round_size, stats.mean_reach, stats.n_pick, s[0], s[1],
            s[2], s[3], s[4], s[5], s[6], s[7]);
}

void run_rounds(magmaData const &data, orth_tree const &tree, double const eps, std::size_t const mu, pick_data &pick,
        dbc_data &dbc, round_stats &stats) noexcept {
    band_limits const own = limits_of(eps, 2, 3), others = limits_of(eps, 1, 1);
    points_view const pts = view_of(data);
    double const reach = mean_reach(tree, pts, limits_of(eps, 1, 3));
    auto const rs = round_size(reach, data.n_dim);
    stats.mean_reach = std::max(stats.mean_reach, reach);
    stats.round_size = std::max(stats.round_size, rs);

    range_data ranges;
    band_data bands;
    shared_data shared;
    d_vec<std::uint32_t> v_vote(data.n_coord, 0);

    auto start = std::chrono::steady_clock::now();
    for (std::uint32_t round = 1;; ++round) {
        pick_points(dbc, rs, pick);
        if (pick.v_pick.empty()) {
            break;
        }
        ++stats.n_round;
        stats.n_pick += pick.v_pick.size();
        stats.step_s[0] += lap(start);
        find_ranges(tree, pts, true, pick.v_pick, nullptr, own, ranges);
        stats.step_s[1] += lap(start);
        calculate_bands(pts, pts, pick.v_pick, ranges, own, bands);
        stats.step_s[2] += lap(start);
        share_selected(data, pick, bands, dbc.v_point_state, shared);
        find_shared_ranges(tree, data.n_dim, others, mu, shared);
        count_shared(pts, others, shared);
        stats.step_s[3] += lap(start);
        collect_shared_pairs(ranges, bands, shared);
        stats.step_s[4] += lap(start);
        process_shared(tree, pick, mu, round, v_vote, shared, dbc);
        stats.step_s[5] += lap(start);
        label_shared(pick, shared, dbc);
        stats.step_s[6] += lap(start);
        update_states(tree, pts, eps, mu, shared, round, v_vote, dbc);
        stats.step_s[7] += lap(start);
    }
}

void share_halos(magmaMPI const &mpi, halo_data const &halo, dbc_data &dbc) noexcept {
    std::size_t const n_send = halo.plan.v_order.size();
    d_vec<std::size_t> v_send(n_send), v_recv;
    std::uint32_t const *const p_order = raw_ptr(halo.plan.v_order);
    point_type *const p_type = raw_ptr(dbc.v_point_type);
    std::size_t *const p_cluster = raw_ptr(dbc.v_cluster_id);
    std::size_t *const p_send = raw_ptr(v_send);
    par::for_each(0, n_send, [=] MAGMA_FN (std::size_t const k) {
        p_send[k] = p_cluster[p_order[k]] << 2 | static_cast<std::size_t>(p_type[p_order[k]]);
    });
    mpi.allToAllv(v_send, halo.plan.v_send_size, halo.plan.v_send_offset, v_recv, halo.plan.v_recv_size,
            halo.plan.v_recv_offset);
    std::uint32_t const *const p_point = raw_ptr(halo.v_point);
    std::size_t const *const p_recv = raw_ptr(v_recv);
    par::for_each(0, v_recv.size(), [=] MAGMA_FN (std::size_t const k) {
        auto const type = static_cast<point_type>(p_recv[k] & 3);
        if (type != point_type::Unknown) {
            p_type[p_point[k]] = type;
        }
        if (p_recv[k] >> 2 != NotClustered >> 2) {
            p_cluster[p_point[k]] = p_recv[k] >> 2;
        }
    });
}

inline constexpr std::size_t may_label = NotClustered - 1;

[[nodiscard]] MAGMA_FN std::size_t halo_tells(point_type const t_type, std::size_t const x, point_type const h_type,
        std::size_t const y) noexcept {
    if (x == NotClustered || t_type == point_type::Core) {
        return h_type == point_type::Core && y != x ? y : NotClustered;
    }
    if (t_type != point_type::Unknown || y == x || (h_type == point_type::Border && y != NotClustered)) {
        return NotClustered;
    }
    return y == NotClustered ? may_label : y;
}

struct node_summary {
    d_vec<std::size_t> v_id;
    d_vec<std::uint8_t> v_core;
    d_vec<std::uint32_t> v_own;
};
inline constexpr std::size_t mixed_ids = NotClustered - 2, no_ids = NotClustered - 3;

void summarise_nodes(orth_tree const &tree, std::size_t const n_dim, dbc_data const &dbc,
        node_summary &summary) noexcept {
    tree_view const nodes = view_of(tree, n_dim);
    std::size_t const n_node = tree.v_level.back();
    summary.v_id.resize(n_node);
    summary.v_core.resize(n_node);
    summary.v_own.resize(n_node);
    point_type const *const p_type = raw_ptr(dbc.v_point_type);
    point_state const *const p_state = raw_ptr(dbc.v_point_state);
    std::size_t const *const p_cluster = raw_ptr(dbc.v_cluster_id);
    std::size_t *const p_id = raw_ptr(summary.v_id);
    std::uint8_t *const p_core = raw_ptr(summary.v_core);
    std::uint32_t *const p_own = raw_ptr(summary.v_own);
    for (std::size_t l = 0; l <= tree.n_level && nodes.n_coord > 0; ++l) {
        par::for_each(tree.v_level[l], tree.v_level[l + 1] - 1, [=] MAGMA_FN (std::size_t const g) {
            std::size_t id = no_ids;
            std::uint8_t core = 1;
            std::uint32_t own = 0;
            for (std::size_t c = l == 0 ? nodes.p_first[g] : nodes.p_child[g];
                 c < (l == 0 ? nodes.p_first[g + 1] : nodes.p_child[g + 1]); ++c) {
                std::size_t const part = l > 0 ? p_id[c] : p_state[c] == point_state::Halo ? no_ids : p_cluster[c];
                if (part == no_ids) {
                    continue;
                }
                if (id == no_ids) {
                    own = l > 0 ? p_own[c] : static_cast<std::uint32_t>(c);
                }
                id = id == no_ids || id == part ? part : mixed_ids;
                core &= l > 0 ? p_core[c] : p_type[c] == point_type::Core;
            }
            p_id[g] = id;
            p_core[g] = core;
            p_own[g] = own;
        });
    }
}

void note_halos(magmaData const &data, orth_tree const &tree, double const eps, halo_data const &halo,
        dbc_data const &dbc, node_summary const &summary, d_vec<std::size_t> &v_other) noexcept {
    tree_view const nodes = view_of(tree, data.n_dim);
    points_view const pts = view_of(data);
    dist_t const eps_sq = squared(eps);
    std::uint32_t const *const p_point = raw_ptr(halo.v_point);
    point_type const *const p_type = raw_ptr(dbc.v_point_type);
    point_state const *const p_state = raw_ptr(dbc.v_point_state);
    std::size_t const *const p_cluster = raw_ptr(dbc.v_cluster_id);
    std::size_t const *const p_id = raw_ptr(summary.v_id);
    std::uint8_t const *const p_core = raw_ptr(summary.v_core);
    std::uint32_t const *const p_own = raw_ptr(summary.v_own);
    std::size_t *const p_other = raw_ptr(v_other);
    par::for_each(0, halo.v_point.size(), [=] MAGMA_FN (std::size_t const k) {
        std::size_t const h = p_point[k], y = p_cluster[h];
        point_type const h_type = p_type[h];
        if (h_type == point_type::Border && y != NotClustered) {
            return;
        }
        walk(nodes, [&](std::size_t const g) {
            float const *const p_min = nodes.p_min + g * nodes.n_dim, *const p_max = nodes.p_max + g * nodes.n_dim;
            if (p_id[g] == no_ids || p_id[g] == y || pts.box_dist_sq(h, p_min, p_max) > eps_sq) {
                return step::next;
            }
            bool const cores = p_id[g] != mixed_ids && p_core[g] != 0;
            bool const whole = pts.box_far_dist_sq(h, p_min, p_max) <= eps_sq;
            if (cores && (whole || h_type != point_type::Core)) {
                if (h_type == point_type::Core) {
                    par::atomic_min(&p_other[p_own[g]], y);
                }
                return step::next;
            }
            if (g >= nodes.n_leaf) {
                return step::down;
            }
            for (std::size_t t = nodes.p_first[g]; t < nodes.p_first[g + 1]; ++t) {
                if (p_state[t] == point_state::Halo || (!whole && pts.dist_sq(h, t) > eps_sq)) {
                    continue;
                }
                std::size_t const told = halo_tells(p_type[t], p_cluster[t], h_type, y);
                if (told != NotClustered) {
                    par::atomic_min(&p_other[t], told);
                }
                if (cores) {
                    break;
                }
            }
            return step::next;
        });
    });
}

template <typename F>
d_vec<std::uint64_t> link_keys(std::size_t const n, std::size_t const *const p_a, std::size_t const *const p_b,
        F const &links) noexcept {
    d_vec<std::uint32_t> const v_link = indices_where(n, links);
    d_vec<std::uint64_t> v_key(2 * v_link.size());
    std::uint32_t const *const p_link = raw_ptr(v_link);
    std::uint64_t *const p_key = raw_ptr(v_key);
    par::for_each(0, v_key.size(), [=] MAGMA_FN (std::size_t const k) {
        std::uint64_t const a = p_a[p_link[k / 2]], b = p_b[p_link[k / 2]];
        p_key[k] = (a < b ? a : b) << 32 | (k % 2 == 0 ? a : b);
    });
    return v_key;
}

inline constexpr std::size_t cell_links = 32, cell_link_tries = 65536;

std::size_t link_dense_cells(magmaData const &data, orth_tree const &tree, double const eps, std::size_t const mu,
        dbc_data &dbc) noexcept {
    tree_view const nodes = view_of(tree, data.n_dim);
    points_view const points = view_of(data);
    std::size_t const n_dim = data.n_dim;
    dist_t const eps_sq = squared(eps);
    d_vec<std::uint32_t> const v_dense = indices_where(data.n_coord == 0 ? 0 : nodes.n_leaf,
            [=] MAGMA_FN (std::uint32_t const c) { return nodes.size(c) >= mu; });
    std::size_t const n_dense = v_dense.size();
    d_vec<std::size_t> v_a(n_dense * cell_links, NotClustered), v_b(n_dense * cell_links, NotClustered);
    std::uint32_t const *const p_dense = raw_ptr(v_dense);
    std::size_t const *const p_cluster = raw_ptr(dbc.v_cluster_id);
    std::size_t *const p_a = raw_ptr(v_a), *const p_b = raw_ptr(v_b);
    par::for_each(0, n_dense, [=] MAGMA_FN (std::size_t const j) {
        std::size_t const c = p_dense[j];
        float const *const c_min = nodes.p_min + c * n_dim, *const c_max = nodes.p_max + c * n_dim;
        std::size_t n = 0;
        for_each_range_near(nodes, c_min, c_max, eps_sq, [&](std::size_t const begin, std::size_t const end) {
            for (std::size_t g = nodes.p_cell[begin]; g <= nodes.p_cell[end - 1] && n < cell_links; ++g) {
                if (g <= c || nodes.size(g) < mu) {
                    continue;
                }
                float const *const g_min = nodes.p_min + g * n_dim, *const g_max = nodes.p_max + g * n_dim;
                bool linked = boxes_dist_sq(c_min, c_max, g_min, g_max, n_dim, true) <= eps_sq;
                std::size_t tries = 0;
                for (std::size_t a = nodes.p_first[c]; !linked && tries < cell_link_tries && a < nodes.p_first[c + 1];
                     ++a) {
                    if (points.box_dist_sq(a, g_min, g_max) > eps_sq) {
                        continue;
                    }
                    for (std::size_t b = nodes.p_first[g];
                         !linked && tries < cell_link_tries && b < nodes.p_first[g + 1]; ++b, ++tries) {
                        linked = points.dist_sq(a, b) <= eps_sq;
                    }
                }
                if (linked) {
                    p_a[j * cell_links + n] = p_cluster[nodes.p_first[c]];
                    p_b[j * cell_links + n++] = p_cluster[nodes.p_first[g]];
                }
            }
            return n < cell_links;
        });
    });
    d_vec<std::uint64_t> v_key = link_keys(v_a.size(), raw_ptr(v_a), raw_ptr(v_b),
            [=] MAGMA_FN (std::uint32_t const t) { return p_a[t] != NotClustered; });
    std::size_t const n_link = v_key.size() / 2;
    unite_ids(magmaMPI::self(), v_key, nullptr, 0, {&dbc.v_cluster_id});
    return n_link;
}

std::pair<std::size_t, std::size_t> apply_halos(magmaMPI const &mpi, d_vec<std::size_t> const &v_before,
        d_vec<std::size_t> &v_other, dbc_data &dbc) noexcept {
    std::size_t const n = v_other.size();
    point_type const *const p_type = raw_ptr(dbc.v_point_type);
    point_state *const p_state = raw_ptr(dbc.v_point_state);
    std::size_t *const p_cluster = raw_ptr(dbc.v_cluster_id);
    std::size_t *const p_other = raw_ptr(v_other);
    std::size_t const *const p_before = raw_ptr(v_before);
    d_vec<std::uint64_t> v_key = link_keys(n, p_cluster, p_other, [=] MAGMA_FN (std::uint32_t const t) {
        return p_state[t] != point_state::Halo && p_type[t] == point_type::Core && p_other[t] != NotClustered;
    });
    d_vec<std::uint64_t> const v_local = link_keys(v_before.size(), p_before, p_cluster,
            [=] MAGMA_FN (std::uint32_t const t) {
                return p_state[t] != point_state::Halo && p_before[t] != NotClustered &&
                       p_before[t] != p_cluster[t];
            });
    std::size_t const n_key = v_key.size();
    v_key.resize(n_key + v_local.size());
    par::copy(v_local, 0, v_local.size(), v_key, n_key);
    unite_ids(mpi, v_key, nullptr, 0, {&dbc.v_cluster_id, &v_other});
    d_vec<std::size_t> v_woken(1, 0);
    std::size_t *const p_woken = raw_ptr(v_woken);
    par::for_each(0, n, [=] MAGMA_FN (std::size_t const t) {
        if (p_state[t] == point_state::Halo || p_other[t] == NotClustered) {
            return;
        }
        if (p_cluster[t] == NotClustered) {
            p_cluster[t] = p_other[t];
        } else if (p_type[t] == point_type::Unknown && p_other[t] != p_cluster[t]) {
            p_state[t] = point_state::Needed;
            par::atomic_add(p_woken, std::size_t{1});
        }
    });
    return {(n_key + v_local.size()) / 2, par::reduce(v_woken, 0, 1, std::size_t{0})};
}

void agree_on_halos(magmaMPI const &mpi, magmaData const &data, orth_tree const &tree, double const eps,
        std::size_t const mu, halo_data const &halo, pick_data &pick, dbc_data &dbc, round_stats &stats) noexcept {
    node_summary summary;
    d_vec<std::size_t> v_before, v_other(data.n_coord);
    for (std::size_t n_link = 1, n_woken = 0; n_link + n_woken > 0;) {
        share_halos(mpi, halo, dbc);
        summarise_nodes(tree, data.n_dim, dbc, summary);
        par::fill(v_other, 0, v_other.size(), NotClustered);
        note_halos(data, tree, eps, halo, dbc, summary, v_other);
        std::tie(n_link, n_woken) = apply_halos(mpi, v_before, v_other, dbc);
        n_link = mpi.allReduce(n_link, magmaMPI::Op::sum);
        n_woken = mpi.allReduce(n_woken, magmaMPI::Op::sum);
        if (mpi.rank == 0) {
            std::printf("across the borders of the ranks: %zu cores link clusters, %zu points woken\n", n_link,
                    n_woken);
        }
        if (n_link + n_woken > 0) {
            v_before = dbc.v_cluster_id;
            run_rounds(data, tree, eps, mu, pick, dbc, stats);
        }
    }
}

template <typename T>
void keep(d_vec<std::uint32_t> const &v_kept, d_vec<T> &v) noexcept {
    d_vec<T> v_new(v_kept.size());
    std::uint32_t const *const p_kept = raw_ptr(v_kept);
    T const *const p_old = raw_ptr(v);
    T *const p_new = raw_ptr(v_new);
    par::for_each(0, v_kept.size(), [=] MAGMA_FN (std::size_t const k) { p_new[k] = p_old[p_kept[k]]; });
    v = std::move(v_new);
}

void drop_halos(dbc_data &dbc, d_vec<std::uint32_t> &v_id) noexcept {
    point_state const *const p_state = raw_ptr(dbc.v_point_state);
    d_vec<std::uint32_t> const v_kept = indices_where(v_id.size(),
            [=] MAGMA_FN (std::uint32_t const i) { return p_state[i] != point_state::Halo; });
    keep(v_kept, dbc.v_cluster_id);
    keep(v_kept, dbc.v_point_type);
    keep(v_kept, dbc.v_point_state);
    keep(v_kept, v_id);
}

class lazyDBC {
public:
    lazyDBC(magmaMPI const &mpi, magmaData &data) : mpi(mpi), data(data) {
        calculate_data_bounds(mpi, view_of(data), bounds);
    }

    [[nodiscard]] bool distances_fit() const noexcept {
        return data.n_total == 0 || squared_distances_fit(bounds);
    }

    [[nodiscard]] bool cells_fit(double const eps) const noexcept {
        return data.n_total == 0 || grid_fits(bounds, eps);
    }

    [[nodiscard]] bool cluster(double const eps, std::size_t const mu, std::size_t const free_bytes) noexcept {
        auto start = std::chrono::steady_clock::now();
        d_vec<std::uint32_t> v_gid = partition_points(mpi, data, eps);
        std::size_t const n_own = data.n_coord, n_dim = data.n_dim;
        d_vec<std::uint32_t> v_place;
        halo_data halo;
        bool with_halos = false, built = false;
        if (mpi.n_nodes > 1) {
            calculate_data_bounds(mpi, view_of(data), bounds);
            std::size_t n_halo = plan_halos(mpi, view_of(data), bounds, eps, halo);
            auto const rank = static_cast<std::size_t>(mpi.rank);
            with_halos = halos_fit(mpi, n_own + n_halo, most_nodes(bounds, eps, rank, n_dim, n_own + n_halo), n_dim,
                    free_bytes);
            if (!with_halos) {
                stats.partition += lap(start);
                v_place = build_tree(data, bounds, eps, v_gid, tree);
                built = true;
                stats.tree += lap(start);
                v_gid = tree.v_id;
                n_halo = plan_halos(mpi, view_of(data), bounds, eps, halo);
                double const per_point = n_own == 0 ? 0
                        : static_cast<double>(tree.v_level.back()) / static_cast<double>(n_own);
                with_halos = halos_fit(mpi, n_own + n_halo, per_point * static_cast<double>(n_own + n_halo), n_dim,
                        free_bytes);
            }
            std::printf("rank %d %s %zu halo points\n", mpi.rank, with_halos ? "takes" : "would take", n_halo);
            if (!with_halos) {
                return false;
            }
            tree = orth_tree();
            built = false;
            add_halos(mpi, halo, data, v_gid);
        }
        stats.partition += lap(start);
        if (!built) {
            v_place = build_tree(data, bounds, eps, v_gid, tree);
        }
        std::size_t const n = data.n_coord;
        dbc_data dbc_results{
            .v_cluster_id  = d_vec<std::size_t>(n, NotClustered),
            .v_point_type  = d_vec<point_type>(n, point_type::Unknown),
            .v_point_state = d_vec<point_state>(n, point_state::Undefined),
        };
        pick_data pick;
        shuffle_points(data, tree, std::random_device{}(), pick);
        if (with_halos) {
            place_halos(v_place, n_own, halo, dbc_results.v_point_state);
        }
        stats.tree += lap(start);
        settle_cells(data, tree, eps, mu, dbc_results);
        print_cells(mpi.rank, tree, dbc_results, link_dense_cells(data, tree, eps, mu, dbc_results));
        stats.cells = lap(start);
        run_rounds(data, tree, eps, mu, pick, dbc_results, stats.in_rounds);
        mpi.allReduce(0, magmaMPI::Op::max);
        stats.rounds = lap(start);
        if (with_halos) {
            agree_on_halos(mpi, data, tree, eps, mu, halo, pick, dbc_results, stats.in_rounds);
            stats.agreement = lap(start);
            drop_halos(dbc_results, tree.v_id);
        }
        mark_noise(dbc_results);
        print_rounds(mpi.rank, stats.in_rounds);
        results = std::move(dbc_results);
        return true;
    }

    void print_phases() const {
        double const phase[5] = {stats.partition, stats.tree, stats.cells, stats.rounds, stats.agreement};
        double slowest[5];
        for (int k = 0; k < 5; ++k) {
            slowest[k] = mpi.allReduce(phase[k], magmaMPI::Op::max);
        }
        std::size_t const n_round = mpi.allReduce(stats.in_rounds.n_round, magmaMPI::Op::max);
        std::size_t const n_pick = mpi.allReduce(stats.in_rounds.n_pick, magmaMPI::Op::sum);
        if (mpi.rank == 0) {
            std::printf("phases: partition %.3f s, tree %.3f s, cells %.3f s, rounds %.3f s, agreement %.3f s\n",
                    slowest[0], slowest[1], slowest[2], slowest[3], slowest[4]);
            std::printf("rounds: %zu on the rank with the most, %zu picks on all ranks\n", n_round, n_pick);
        }
    }

    [[nodiscard]] label_counts counts() const {
        return count_labels(mpi, results);
    }

    [[nodiscard]] bool write_labels(std::string const &path) const {
        d_vec<std::int64_t> v_cluster;
        d_vec<std::uint8_t> v_core;
        labels_of_points(results, cluster_ids(mpi, results), v_cluster, v_core);
        labels_to_blocks(mpi, data.n_total, tree.v_id, v_cluster, v_core);
        magmaData block;
        block.n_total = data.n_total;
        block.n_dim = data.n_dim;
        block.n_coord = v_cluster.size();
        block.offset = data.offset;
        return mpi.write_labels(path, block, h_vec<std::int64_t>(v_cluster), h_vec<std::uint8_t>(v_core));
    }

private:
    magmaMPI const &mpi;
    magmaData &data;
    bounds_data bounds;
    orth_tree tree;
    dbc_data results;
    struct {
        double partition, tree, cells, rounds, agreement;
        round_stats in_rounds;
    } stats{};
};

char const *option_text(int const argc, char **argv, char const *const name, char const *const fallback) noexcept {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], name) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

double option_number(int const argc, char **argv, char const *const name) noexcept {
    char const *const text = option_text(argc, argv, name, "");
    char *end = nullptr;
    double const value = std::strtod(text, &end);
    return end != text && *end == '\0' ? value : std::numeric_limits<double>::quiet_NaN();
}

int main(int argc, char** argv) {
    auto program_start = std::chrono::steady_clock::now();
    magmaMPI::init(&argc, &argv);
    auto const mpi = magmaMPI::build();
    auto const fail = [&](std::string const &error) {
        if (mpi.rank == 0 && !error.empty()) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
        }
        magmaMPI::finalize();
        return EXIT_FAILURE;
    };

    double const eps = option_number(argc, argv, "-e"), mu = option_number(argc, argv, "-m");
    if (!std::isfinite(eps) || eps <= 0 || !std::isfinite(mu) || mu < 1) {
        return fail("give eps > 0 with -e and minPts >= 1 with -m, e.g. -e 0.01 -m 20");
    }
    double const free_gib = option_number(argc, argv, "-g");
    std::string const dataset = option_text(argc, argv, "-d", "DBSCAN"), output = option_text(argc, argv, "-o", "");
    if (std::string const error = output.empty() ? "" : magmaMPI::label_file_error(output); !error.empty()) {
        return fail(error);
    }

    auto start = std::chrono::steady_clock::now();
    magmaData data = mpi.load_input(dataset);
    double const read_s = lap(start);
    std::size_t constexpr min_split = 32;
    if (mpi.n_nodes > 1 && data.n_total < min_split) {
        return fail("the input has " + std::to_string(data.n_total) + " points: with fewer than "
                + std::to_string(min_split) + " points, run on a single rank");
    }
    if (mpi.rank == 0) {
        std::printf("%zu points with %zu dimensions, split over %d ranks\n", data.n_total, data.n_dim, mpi.n_nodes);
    }
    std::printf("rank %d has %zu points\n", mpi.rank, data.n_coord);

    lazyDBC dbc(mpi, data);
    if (!dbc.distances_fit()) {
        return fail("the input's coordinates span too far: distances would overflow");
    }
    if (!dbc.cells_fit(eps)) {
        return fail("eps is too small for the extent of the input: its grid has too many cells");
    }
    if (!dbc.cluster(eps, mu, free_gib >= 0 ? static_cast<std::size_t>(free_gib * (1ull << 30))
                                            : par::free_bytes(magmaMPI::ranks_sharing_memory()))) {
        return fail("the memory does not allow every rank its halo: run on more ranks or nodes, or state the memory "
                "a rank can take with -g");
    }
    double const cluster_s = lap(start);

    if (!output.empty() && !dbc.write_labels(output)) {
        return fail("");
    }
    double const write_s = output.empty() ? 0 : lap(start);

    dbc.print_phases();
    double const phase[3] = {mpi.allReduce(read_s, magmaMPI::Op::max), mpi.allReduce(cluster_s, magmaMPI::Op::max),
                             mpi.allReduce(write_s, magmaMPI::Op::max)};
    label_counts const count = dbc.counts();
    double const total_s = mpi.allReduce(lap(program_start), magmaMPI::Op::max);
    if (mpi.rank == 0) {
        std::printf("read input: %.3f s\nclustering: %.3f s\nwrite output: %.3f s\n", phase[0], phase[1], phase[2]);
        std::printf("clusters: %zu\ncore points: %zu\npoints of undetermined type: %zu\nnoise points: %zu\n",
                count.clusters, count.core, count.undetermined, count.noise);
        std::printf("Total time (everything): %.3f s\n", total_s);
    }
    magmaMPI::finalize();
    return 0;
}
