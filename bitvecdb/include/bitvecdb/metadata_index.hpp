#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "bitvecdb/common.hpp"

namespace bitvecdb {

// Generic typed metadata store with compact inverted indices & binary-searchable int64 arrays.
// Supports fast cardinality/selectivity estimation for the FANNS query router.
class MetadataIndex {
public:
    void clear();
    void ensure_capacity(uint32_t doc_id);

    void upsert(uint32_t doc_id, const MetadataRecord& rec);
    void remove(uint32_t doc_id);

    // Evaluates predicate `filter` over `max_doc_id` active slots.
    // Returns sorted matching doc_ids AND a dense O(1) lookup bitmask (uint8_t per slot).
    struct FilterEvaluation {
        std::vector<uint32_t> matching_ids;
        std::vector<uint8_t> mask;
        uint64_t active_docs = 0;
        double selectivity = 1.0;
    };

    FilterEvaluation evaluate(const MetadataFilter& filter, const std::vector<uint8_t>& tombstones) const;

    // Fast selectivity estimate without full materialization when possible.
    double estimate_selectivity(const MetadataFilter& filter, const std::vector<uint8_t>& tombstones) const;

    const MetadataRecord& get_record(uint32_t doc_id) const { return records_[doc_id]; }
    uint32_t capacity() const { return static_cast<uint32_t>(records_.size()); }
    uint64_t active_count(const std::vector<uint8_t>& tombstones) const;

private:
    std::vector<MetadataRecord> records_;
    std::vector<uint8_t> present_;

    // Inverted index: field -> value -> sorted list of doc_ids
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<uint32_t>>> str_inv_;
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<uint32_t>>> set_inv_;

    // Sorted int64 index per field (kept sorted lazily or on mutation)
    mutable std::unordered_map<std::string, std::vector<std::pair<int64_t, uint32_t>>> int_sorted_;
    mutable std::unordered_map<std::string, bool> int_dirty_;

    void ensure_int_sorted(const std::string& field) const;
    std::vector<uint32_t> eval_int_pred(const IntPredicate& p, const std::vector<uint8_t>& tombstones) const;
    std::vector<uint32_t> eval_str_pred(const StrPredicate& p, bool is_set, const std::vector<uint8_t>& tombstones) const;
};

}  // namespace bitvecdb
