#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bitvecdb {

enum class SyncPolicy : uint8_t {
    FSYNC_EACH = 0,
    GROUP_COMMIT = 1,
    NONE = 2,
};

enum class RoutingStrategy : uint8_t {
    EXACT_SIMD = 0,
    ACORN_1 = 1,
    HNSW_FILTERED = 2,
};

inline const char* routing_strategy_name(RoutingStrategy s) {
    switch (s) {
        case RoutingStrategy::EXACT_SIMD:
            return "EXACT_SIMD";
        case RoutingStrategy::ACORN_1:
            return "ACORN_1";
        case RoutingStrategy::HNSW_FILTERED:
            return "HNSW_FILTERED";
    }
    return "UNKNOWN";
}

enum class FilterOp : uint8_t {
    EQ = 0,
    LE = 1,
    GE = 2,
    BETWEEN = 3,
    IN_SET = 4,
};

struct IntPredicate {
    std::string field;
    FilterOp op = FilterOp::LE;
    int64_t val1 = 0;
    int64_t val2 = 0;
};

struct StrPredicate {
    std::string field;
    FilterOp op = FilterOp::EQ;
    std::vector<std::string> values;
};

struct MetadataFilter {
    std::vector<IntPredicate> int_preds;
    std::vector<StrPredicate> str_preds;
    // Also supports checking membership in generic tag sets (e.g., entities/labels)
    std::vector<StrPredicate> set_preds;

    bool empty() const {
        return int_preds.empty() && str_preds.empty() && set_preds.empty();
    }
};

struct MetadataRecord {
    std::unordered_map<std::string, int64_t> int_fields;
    std::unordered_map<std::string, std::string> str_fields;
    std::unordered_map<std::string, std::vector<std::string>> set_fields;
};

struct DocumentInput {
    std::string ext_id;
    std::vector<float> vector;
    std::string text;
    MetadataRecord metadata;
};

struct EdgeRecord {
    std::string src_id;
    std::string dst_id;
    std::string edge_type;
    double weight = 1.0;
    int64_t valid_from = 0;
    int64_t valid_to = 0;      // 0 or INT64_MAX => open-ended when has_valid_to == false
    bool has_valid_to = false;
    int64_t recorded_at = 0;
};

struct SearchStats {
    RoutingStrategy strategy_used = RoutingStrategy::EXACT_SIMD;
    double selectivity = 1.0;
    uint64_t candidate_count = 0;
    uint64_t active_docs = 0;
    uint64_t nodes_visited = 0;
    uint64_t distance_computations = 0;
    double latency_us = 0.0;
    bool avx2_enabled = false;
};

struct ScoredDoc {
    std::string ext_id;
    float score = 0.0f;
    MetadataRecord metadata;
    std::string text;
    std::unordered_map<std::string, uint32_t> component_ranks;
};

struct GraphNeighbor {
    std::string node_id;
    std::string edge_type;
    uint32_t hop = 1;
    double weight = 1.0;
    int64_t valid_from = 0;
    int64_t recorded_at = 0;
};

}  // namespace bitvecdb
