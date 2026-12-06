#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace bitvecdb {

// Compact C++17 inverted index with Okapi BM25 scoring and predicate filter masking.
class BM25InvertedIndex {
public:
    BM25InvertedIndex(double k1 = 1.5, double b = 0.75);

    void clear();
    void index_document(uint32_t doc_id, const std::string& text);
    void remove_document(uint32_t doc_id);

    struct Hit {
        uint32_t doc_id;
        float score;
    };

    // If `allowed_mask` is non-empty, only doc_ids with allowed_mask[id] == 1 are scored.
    std::vector<Hit> search(
        const std::string& query,
        uint32_t top_k,
        const std::vector<uint8_t>* allowed_mask = nullptr,
        const std::vector<uint8_t>* tombstones = nullptr
    ) const;

    static std::vector<std::string> tokenize(const std::string& text);

private:
    double k1_;
    double b_;

    struct Posting {
        uint32_t doc_id;
        uint32_t tf;
    };

    std::unordered_map<std::string, std::vector<Posting>> postings_;
    std::vector<uint32_t> doc_lengths_;
    std::vector<uint8_t> active_;
    uint64_t total_docs_ = 0;
    uint64_t total_terms_ = 0;
};

}  // namespace bitvecdb
