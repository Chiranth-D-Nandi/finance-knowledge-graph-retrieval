#include "bitvecdb/hnsw_acorn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <queue>
#include <unordered_set>

namespace bitvecdb {

HNSWAcornIndex::HNSWAcornIndex(HNSWConfig cfg) : cfg_(cfg), rng_(cfg.seed) {}

void HNSWAcornIndex::configure(size_t dim, HNSWConfig cfg) {
    cfg_ = cfg;
    rng_.seed(cfg_.seed);
    arena_.configure(dim);
    deleted_.clear();
    levels_.clear();
    max_level_ = -1;
    enter_point_ = -1;
}

void HNSWAcornIndex::clear() {
    arena_.clear();
    deleted_.clear();
    levels_.clear();
    max_level_ = -1;
    enter_point_ = -1;
}

int HNSWAcornIndex::random_level() {
    const double mult = 1.0 / std::log(static_cast<double>(std::max<uint32_t>(2, cfg_.M)));
    std::uniform_real_distribution<double> dist(1e-9, 1.0);
    return static_cast<int>(-std::log(dist(rng_)) * mult);
}

bool HNSWAcornIndex::is_deleted(uint32_t doc_id) const {
    return doc_id >= deleted_.size() || deleted_[doc_id] != 0;
}

void HNSWAcornIndex::mark_deleted(uint32_t doc_id) {
    if (doc_id < deleted_.size()) {
        deleted_[doc_id] = 1;
    }
}

std::vector<uint32_t> HNSWAcornIndex::search_layer_unfiltered(
    const float* query, uint32_t entry, int level, uint32_t ef, uint64_t& dist_ops
) const {
    using Pair = std::pair<float, uint32_t>; // cosine similarity
    struct MinCmp {
        bool operator()(const Pair& a, const Pair& b) const { return a.first > b.first; }
    };
    struct MaxCmp {
        bool operator()(const Pair& a, const Pair& b) const { return a.first < b.first; }
    };

    std::priority_queue<Pair, std::vector<Pair>, MaxCmp> candidates;
    std::priority_queue<Pair, std::vector<Pair>, MinCmp> top_results;
    std::unordered_set<uint32_t> visited;
    visited.reserve(ef * 2);

    float entry_sim = dot_product_simd(query, arena_.get(entry), arena_.dim());
    ++dist_ops;
    candidates.emplace(entry_sim, entry);
    top_results.emplace(entry_sim, entry);
    visited.insert(entry);

    while (!candidates.empty()) {
        auto [c_sim, c_id] = candidates.top();
        candidates.pop();

        float worst_sim = top_results.size() >= ef ? top_results.top().first : -2.0f;
        if (c_sim < worst_sim && top_results.size() >= ef) {
            break;
        }

        if (level < static_cast<int>(levels_[c_id].size())) {
            for (uint32_t nb : levels_[c_id][level]) {
                if (!visited.insert(nb).second) continue;
                float nb_sim = dot_product_simd(query, arena_.get(nb), arena_.dim());
                ++dist_ops;

                if (top_results.size() < ef || nb_sim > top_results.top().first) {
                    candidates.emplace(nb_sim, nb);
                    top_results.emplace(nb_sim, nb);
                    if (top_results.size() > ef) {
                        top_results.pop();
                    }
                }
            }
        }
    }

    std::vector<Pair> sorted;
    sorted.reserve(top_results.size());
    while (!top_results.empty()) {
        sorted.push_back(top_results.top());
        top_results.pop();
    }
    std::sort(sorted.begin(), sorted.end(), [](const Pair& a, const Pair& b) {
        return a.first > b.first;
    });

    std::vector<uint32_t> ids;
    ids.reserve(sorted.size());
    for (const auto& p : sorted) ids.push_back(p.second);
    return ids;
}

void HNSWAcornIndex::add_or_update(uint32_t doc_id, const float* raw_vec, size_t dim) {
    if (arena_.dim() == 0) {
        arena_.configure(dim);
    }
    std::vector<float> norm_vec(dim, 0.0f);
    normalize_vector(raw_vec, norm_vec.data(), dim);

    if (doc_id >= levels_.size()) {
        levels_.resize(doc_id + 1);
        deleted_.resize(doc_id + 1, 1);
    }
    arena_.overwrite(doc_id, norm_vec.data(), dim);
    deleted_[doc_id] = 0;

    // If re-updating an existing linked node, reuse its existing graph slots cleanly or re-link
    int lvl = levels_[doc_id].empty() ? random_level() : static_cast<int>(levels_[doc_id].size()) - 1;
    levels_[doc_id].assign(lvl + 1, {});

    if (enter_point_ < 0) {
        enter_point_ = static_cast<int32_t>(doc_id);
        max_level_ = lvl;
        return;
    }

    uint64_t dist_ops = 0;
    uint32_t curr = static_cast<uint32_t>(enter_point_);
    float curr_sim = dot_product_simd(norm_vec.data(), arena_.get(curr), dim);

    // Greedy descent from max_level_ down to lvl + 1
    for (int l = max_level_; l > lvl; --l) {
        bool changed = true;
        while (changed) {
            changed = false;
            if (l < static_cast<int>(levels_[curr].size())) {
                for (uint32_t nb : levels_[curr][l]) {
                    float s = dot_product_simd(norm_vec.data(), arena_.get(nb), dim);
                    if (s > curr_sim) {
                        curr_sim = s;
                        curr = nb;
                        changed = true;
                    }
                }
            }
        }
    }

    int top_connect = std::min(lvl, max_level_);
    for (int l = top_connect; l >= 0; --l) {
        uint32_t max_deg = (l == 0) ? (cfg_.M * 2) : cfg_.M;
        auto neighbors = search_layer_unfiltered(norm_vec.data(), curr, l, cfg_.ef_construction, dist_ops);
        if (neighbors.size() > max_deg) neighbors.resize(max_deg);

        for (uint32_t nb : neighbors) {
            if (nb == doc_id) continue;
            levels_[doc_id][l].push_back(nb);
            if (l < static_cast<int>(levels_[nb].size())) {
                auto& nb_list = levels_[nb][l];
                if (std::find(nb_list.begin(), nb_list.end(), doc_id) == nb_list.end()) {
                    nb_list.push_back(doc_id);
                    if (nb_list.size() > max_deg) {
                        // Prune weakest neighbor by cosine similarity
                        const float* nb_vec = arena_.get(nb);
                        std::sort(nb_list.begin(), nb_list.end(), [&](uint32_t a, uint32_t b) {
                            return dot_product_simd(nb_vec, arena_.get(a), dim) >
                                   dot_product_simd(nb_vec, arena_.get(b), dim);
                        });
                        nb_list.resize(max_deg);
                    }
                }
            }
        }
        if (!neighbors.empty()) {
            curr = neighbors[0];
        }
    }

    if (lvl > max_level_) {
        max_level_ = lvl;
        enter_point_ = static_cast<int32_t>(doc_id);
    }
}

std::vector<HNSWAcornIndex::RawHit> HNSWAcornIndex::exact_simd_scan(
    const float* query,
    uint32_t top_k,
    const MetadataIndex::FilterEvaluation* filter_eval,
    uint64_t& dist_ops
) const {
    using Pair = std::pair<float, uint32_t>;
    struct MinCmp {
        bool operator()(const Pair& a, const Pair& b) const { return a.first > b.first; }
    };
    std::priority_queue<Pair, std::vector<Pair>, MinCmp> heap;
    const size_t dim = arena_.dim();

    auto score_id = [&](uint32_t id) {
        if (is_deleted(id)) return;
        float s = dot_product_simd(query, arena_.get(id), dim);
        ++dist_ops;
        if (heap.size() < top_k) {
            heap.emplace(s, id);
        } else if (s > heap.top().first) {
            heap.pop();
            heap.emplace(s, id);
        }
    };

    if (filter_eval != nullptr) {
        for (uint32_t id : filter_eval->matching_ids) {
            score_id(id);
        }
    } else {
        for (uint32_t id = 0; id < arena_.size(); ++id) {
            score_id(id);
        }
    }

    std::vector<RawHit> out;
    out.reserve(heap.size());
    while (!heap.empty()) {
        out.push_back(RawHit{heap.top().second, heap.top().first});
        heap.pop();
    }
    std::sort(out.begin(), out.end(), [](const RawHit& a, const RawHit& b) {
        return a.score > b.score;
    });
    return out;
}

std::vector<HNSWAcornIndex::RawHit> HNSWAcornIndex::naive_postfilter_hnsw(
    const float* query,
    uint32_t top_k,
    const MetadataIndex::FilterEvaluation* filter_eval,
    uint64_t& nodes_visited,
    uint64_t& dist_ops
) const {
    if (enter_point_ < 0 || arena_.size() == 0) return {};

    uint32_t curr = static_cast<uint32_t>(enter_point_);
    float curr_sim = dot_product_simd(query, arena_.get(curr), arena_.dim());
    ++dist_ops;
    for (int l = max_level_; l > 0; --l) {
        bool changed = true;
        while (changed) {
            changed = false;
            if (l < static_cast<int>(levels_[curr].size())) {
                for (uint32_t nb : levels_[curr][l]) {
                    float s = dot_product_simd(query, arena_.get(nb), arena_.dim());
                    ++dist_ops;
                    if (s > curr_sim) {
                        curr_sim = s;
                        curr = nb;
                        changed = true;
                    }
                }
            }
        }
    }

    uint32_t ef = std::max<uint32_t>(cfg_.ef_search, top_k * 2);
    auto raw_ids = search_layer_unfiltered(query, curr, 0, ef, dist_ops);
    nodes_visited = raw_ids.size();

    std::vector<RawHit> out;
    for (uint32_t id : raw_ids) {
        if (is_deleted(id)) continue;
        if (filter_eval && (id >= filter_eval->mask.size() || filter_eval->mask[id] == 0)) continue;
        float s = dot_product_simd(query, arena_.get(id), arena_.dim());
        out.push_back(RawHit{id, s});
        if (out.size() >= top_k) break;
    }
    return out;
}

std::vector<HNSWAcornIndex::RawHit> HNSWAcornIndex::acorn_or_filtered_hnsw(
    const float* query,
    uint32_t top_k,
    const MetadataIndex::FilterEvaluation* filter_eval,
    bool enable_acorn_two_hop,
    uint64_t& nodes_visited,
    uint64_t& dist_ops
) const {
    if (enter_point_ < 0 || arena_.size() == 0) return {};
    const size_t dim = arena_.dim();
    auto passes = [&](uint32_t id) -> bool {
        if (is_deleted(id)) return false;
        if (!filter_eval) return true;
        return id < filter_eval->mask.size() && filter_eval->mask[id] != 0;
    };

    // Multi-start greedy entry: start from HNSW enter point + up to 4 seeded valid nodes to avoid trapped islands
    using Pair = std::pair<float, uint32_t>;
    struct MinCmp {
        bool operator()(const Pair& a, const Pair& b) const { return a.first > b.first; }
    };
    struct MaxCmp {
        bool operator()(const Pair& a, const Pair& b) const { return a.first < b.first; }
    };

    uint32_t curr = static_cast<uint32_t>(enter_point_);
    float curr_sim = dot_product_simd(query, arena_.get(curr), dim);
    ++dist_ops;

    for (int l = max_level_; l > 0; --l) {
        bool changed = true;
        while (changed) {
            changed = false;
            if (l < static_cast<int>(levels_[curr].size())) {
                for (uint32_t nb : levels_[curr][l]) {
                    float s = dot_product_simd(query, arena_.get(nb), dim);
                    ++dist_ops;
                    if (s > curr_sim) {
                        curr_sim = s;
                        curr = nb;
                        changed = true;
                    }
                }
            }
        }
    }

    uint32_t ef = std::max<uint32_t>(cfg_.ef_search, top_k * 4);
    if (filter_eval != nullptr) {
        ef = std::max<uint32_t>(cfg_.ef_search * 3, top_k * 12);
    }
    std::priority_queue<Pair, std::vector<Pair>, MaxCmp> candidates;
    std::priority_queue<Pair, std::vector<Pair>, MinCmp> valid_results;
    std::vector<uint8_t> visited(arena_.size(), 0);

    auto push_seed = [&](uint32_t id) {
        if (id >= visited.size() || visited[id]) return;
        visited[id] = 1;
        float s = dot_product_simd(query, arena_.get(id), dim);
        ++dist_ops;
        candidates.emplace(s, id);
        if (passes(id)) {
            valid_results.emplace(s, id);
            if (valid_results.size() > ef) valid_results.pop();
        }
    };

    push_seed(curr);
    // If ACORN-1 enabled and filter is selective, also seed a few valid predicate anchors across index
    if (enable_acorn_two_hop && filter_eval && !filter_eval->matching_ids.empty()) {
        size_t stride = std::max<size_t>(1, filter_eval->matching_ids.size() / 4);
        for (size_t idx = 0; idx < filter_eval->matching_ids.size(); idx += stride) {
            push_seed(filter_eval->matching_ids[idx]);
        }
    }

    const uint64_t visit_budget = std::max<uint64_t>(ef * 16ULL, 2048ULL);
    while (!candidates.empty() && nodes_visited < visit_budget) {
        auto [c_sim, c_id] = candidates.top();
        candidates.pop();
        ++nodes_visited;

        if (valid_results.size() >= ef && c_sim < valid_results.top().first) {
            break;
        }

        if (levels_[c_id].empty()) continue;
        const auto& hop1 = levels_[c_id][0];
        uint32_t valid_added_1hop = 0;

        for (uint32_t nb : hop1) {
            if (nb >= visited.size() || visited[nb]) continue;
            visited[nb] = 1;

            if (passes(nb)) {
                float s = dot_product_simd(query, arena_.get(nb), dim);
                ++dist_ops;
                ++valid_added_1hop;
                if (valid_results.size() < ef || s > valid_results.top().first) {
                    candidates.emplace(s, nb);
                    valid_results.emplace(s, nb);
                    if (valid_results.size() > ef) valid_results.pop();
                }
            } else if (enable_acorn_two_hop) {
                // ACORN-1 predicate-aware 2-hop expansion: inspect valid 2-hop neighbors behind invalid 1-hop node
                if (!levels_[nb].empty()) {
                    uint32_t two_hop_used = 0;
                    for (uint32_t nb2 : levels_[nb][0]) {
                        if (two_hop_used >= cfg_.acorn_two_hop_cap) break;
                        if (nb2 >= visited.size() || visited[nb2]) continue;
                        if (!passes(nb2)) continue;
                        visited[nb2] = 1;
                        ++two_hop_used;
                        float s2 = dot_product_simd(query, arena_.get(nb2), dim);
                        ++dist_ops;
                        if (valid_results.size() < ef || s2 > valid_results.top().first) {
                            candidates.emplace(s2, nb2);
                            valid_results.emplace(s2, nb2);
                            if (valid_results.size() > ef) valid_results.pop();
                        }
                    }
                }
            } else {
                // High-selectivity filtered HNSW: traverse through non-matching nodes to bridge graph islands
                float s = dot_product_simd(query, arena_.get(nb), dim);
                ++dist_ops;
                if (valid_results.size() < ef || s > valid_results.top().first) {
                    candidates.emplace(s, nb);
                }
            }
        }
        (void)valid_added_1hop;
    }

    std::vector<RawHit> out;
    out.reserve(valid_results.size());
    while (!valid_results.empty()) {
        out.push_back(RawHit{valid_results.top().second, valid_results.top().first});
        valid_results.pop();
    }
    std::sort(out.begin(), out.end(), [](const RawHit& a, const RawHit& b) {
        return a.score > b.score;
    });
    if (out.size() > top_k) out.resize(top_k);
    return out;
}

std::vector<HNSWAcornIndex::RawHit> HNSWAcornIndex::search(
    const float* raw_query,
    size_t dim,
    uint32_t top_k,
    const MetadataIndex::FilterEvaluation* filter_eval,
    SearchStats& out_stats,
    ForcedMode mode
) const {
    auto t0 = std::chrono::steady_clock::now();
    out_stats = SearchStats{};
    out_stats.avx2_enabled = avx2_supported_at_compile_time();

    if (arena_.size() == 0 || dim != arena_.dim() || top_k == 0) {
        return {};
    }

    std::vector<float> q_norm(dim, 0.0f);
    normalize_vector(raw_query, q_norm.data(), dim);

    uint64_t active_docs = filter_eval ? filter_eval->active_docs : arena_.size();
    uint64_t cand_count = filter_eval ? filter_eval->matching_ids.size() : active_docs;
    double sel = filter_eval ? filter_eval->selectivity : 1.0;

    out_stats.active_docs = active_docs;
    out_stats.candidate_count = cand_count;
    out_stats.selectivity = sel;

    if (cand_count == 0) {
        out_stats.strategy_used = RoutingStrategy::EXACT_SIMD;
        return {};
    }

    std::vector<RawHit> hits;
    if (mode == ForcedMode::FORCE_EXACT_SIMD) {
        out_stats.strategy_used = RoutingStrategy::EXACT_SIMD;
        hits = exact_simd_scan(q_norm.data(), top_k, filter_eval, out_stats.distance_computations);
        out_stats.nodes_visited = cand_count;
    } else if (mode == ForcedMode::FORCE_NAIVE_POSTFILTER) {
        out_stats.strategy_used = RoutingStrategy::HNSW_FILTERED;
        hits = naive_postfilter_hnsw(q_norm.data(), top_k, filter_eval, out_stats.nodes_visited, out_stats.distance_computations);
    } else if (mode == ForcedMode::FORCE_ACORN_1) {
        out_stats.strategy_used = RoutingStrategy::ACORN_1;
        hits = acorn_or_filtered_hnsw(q_norm.data(), top_k, filter_eval, true, out_stats.nodes_visited, out_stats.distance_computations);
    } else {
        // FANNS Cost-Based Selectivity Router:
        // < 1% selectivity OR <= exact_scan_threshold -> Exact AVX2 SIMD Scan
        // 1% - 15% selectivity -> ACORN-1 2-hop predicate-aware HNSW
        // > 15% selectivity -> Filtered HNSW
        if (cand_count <= cfg_.exact_scan_threshold || sel < cfg_.exact_selectivity_cutoff) {
            out_stats.strategy_used = RoutingStrategy::EXACT_SIMD;
            hits = exact_simd_scan(q_norm.data(), top_k, filter_eval, out_stats.distance_computations);
            out_stats.nodes_visited = cand_count;
        } else if (sel <= cfg_.acorn_selectivity_cutoff) {
            out_stats.strategy_used = RoutingStrategy::ACORN_1;
            hits = acorn_or_filtered_hnsw(q_norm.data(), top_k, filter_eval, true, out_stats.nodes_visited, out_stats.distance_computations);
        } else {
            out_stats.strategy_used = RoutingStrategy::HNSW_FILTERED;
            hits = acorn_or_filtered_hnsw(q_norm.data(), top_k, filter_eval, false, out_stats.nodes_visited, out_stats.distance_computations);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    out_stats.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return hits;
}

}  // namespace bitvecdb
