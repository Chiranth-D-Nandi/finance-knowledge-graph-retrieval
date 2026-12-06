#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "bitvecdb/common.hpp"
#include "bitvecdb/metadata_index.hpp"
#include "bitvecdb/simd_kernels.hpp"

namespace bitvecdb {

struct HNSWConfig {
    uint32_t M = 16;
    uint32_t ef_construction = 128;
    uint32_t ef_search = 64;
    uint32_t exact_scan_threshold = 2500; // FANNS cardinality floor for Exact AVX2 scan
    double exact_selectivity_cutoff = 0.01;
    double acorn_selectivity_cutoff = 0.15;
    uint32_t acorn_two_hop_cap = 32;      // Bounded 2-hop expansion per failed-predicate node
    uint64_t seed = 42;
};

// Native C++17 HNSW augmented with ACORN-1 predicate-aware 2-hop traversal
// and FANNS cost-based selectivity routing.
class HNSWAcornIndex {
public:
    explicit HNSWAcornIndex(HNSWConfig cfg = HNSWConfig{});

    void configure(size_t dim, HNSWConfig cfg = HNSWConfig{});
    void clear();

    size_t dim() const { return arena_.dim(); }
    uint32_t size() const { return static_cast<uint32_t>(arena_.size()); }

    // Inserts or updates internal slot `doc_id` with unit-normalized vector.
    void add_or_update(uint32_t doc_id, const float* raw_vec, size_t dim);
    void mark_deleted(uint32_t doc_id);
    bool is_deleted(uint32_t doc_id) const;
    const std::vector<uint8_t>& tombstones() const { return deleted_; }
    const AlignedVectorArena& arena() const { return arena_; }

    enum class ForcedMode : uint8_t {
        AUTO_ROUTER = 0,
        FORCE_EXACT_SIMD = 1,
        FORCE_NAIVE_POSTFILTER = 2,
        FORCE_ACORN_1 = 3,
    };

    struct RawHit {
        uint32_t doc_id;
        float score; // cosine similarity (higher is better)
    };

    std::vector<RawHit> search(
        const float* raw_query,
        size_t dim,
        uint32_t top_k,
        const MetadataIndex::FilterEvaluation* filter_eval,
        SearchStats& out_stats,
        ForcedMode mode = ForcedMode::AUTO_ROUTER
    ) const;

private:
    HNSWConfig cfg_;
    AlignedVectorArena arena_;
    std::vector<uint8_t> deleted_;

    // Layered adjacency lists: levels_[node][layer] -> vector of neighbor doc_ids
    std::vector<std::vector<std::vector<uint32_t>>> levels_;
    int32_t max_level_ = -1;
    int32_t enter_point_ = -1;
    std::mt19937_64 rng_;

    int random_level();
    std::vector<uint32_t> search_layer_unfiltered(
        const float* query, uint32_t entry, int level, uint32_t ef, uint64_t& dist_ops
    ) const;

    std::vector<RawHit> exact_simd_scan(
        const float* query,
        uint32_t top_k,
        const MetadataIndex::FilterEvaluation* filter_eval,
        uint64_t& dist_ops
    ) const;

    std::vector<RawHit> acorn_or_filtered_hnsw(
        const float* query,
        uint32_t top_k,
        const MetadataIndex::FilterEvaluation* filter_eval,
        bool enable_acorn_two_hop,
        uint64_t& nodes_visited,
        uint64_t& dist_ops
    ) const;

    std::vector<RawHit> naive_postfilter_hnsw(
        const float* query,
        uint32_t top_k,
        const MetadataIndex::FilterEvaluation* filter_eval,
        uint64_t& nodes_visited,
        uint64_t& dist_ops
    ) const;
};

}  // namespace bitvecdb
