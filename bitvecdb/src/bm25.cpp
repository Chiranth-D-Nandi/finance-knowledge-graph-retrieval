#include "bitvecdb/bm25.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace bitvecdb {

BM25InvertedIndex::BM25InvertedIndex(double k1, double b) : k1_(k1), b_(b) {}

void BM25InvertedIndex::clear() {
    postings_.clear();
    doc_lengths_.clear();
    active_.clear();
    total_docs_ = 0;
    total_terms_ = 0;
}

std::vector<std::string> BM25InvertedIndex::tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char ch : text) {
        if (std::isalnum(ch) || ch == '$' || ch == '%' || ch == '.' || ch == '-') {
            cur.push_back(static_cast<char>(std::tolower(ch)));
        } else {
            // Trim trailing punctuation-only tokens
            while (!cur.empty() && (cur.back() == '.' || cur.back() == '-')) cur.pop_back();
            while (!cur.empty() && (cur.front() == '.' || cur.front() == '-')) cur.erase(cur.begin());
            if (cur.size() >= 2) tokens.push_back(cur);
            cur.clear();
        }
    }
    while (!cur.empty() && (cur.back() == '.' || cur.back() == '-')) cur.pop_back();
    while (!cur.empty() && (cur.front() == '.' || cur.front() == '-')) cur.erase(cur.begin());
    if (cur.size() >= 2) tokens.push_back(cur);
    return tokens;
}

void BM25InvertedIndex::remove_document(uint32_t doc_id) {
    if (doc_id >= active_.size() || !active_[doc_id]) return;
    active_[doc_id] = 0;
    if (total_docs_ > 0) --total_docs_;
    if (total_terms_ >= doc_lengths_[doc_id]) {
        total_terms_ -= doc_lengths_[doc_id];
    }
    doc_lengths_[doc_id] = 0;
}

void BM25InvertedIndex::index_document(uint32_t doc_id, const std::string& text) {
    if (doc_id >= active_.size()) {
        active_.resize(doc_id + 1, 0);
        doc_lengths_.resize(doc_id + 1, 0);
    }
    if (active_[doc_id]) {
        remove_document(doc_id);
    }

    auto toks = tokenize(text);
    std::unordered_map<std::string, uint32_t> tf_map;
    for (const auto& t : toks) {
        ++tf_map[t];
    }

    active_[doc_id] = 1;
    doc_lengths_[doc_id] = static_cast<uint32_t>(toks.size());
    ++total_docs_;
    total_terms_ += toks.size();

    for (const auto& kv : tf_map) {
        auto& plist = postings_[kv.first];
        // Keep posting entries updated in-place if doc_id already existed
        auto it = std::lower_bound(plist.begin(), plist.end(), doc_id, [](const Posting& p, uint32_t id) {
            return p.doc_id < id;
        });
        if (it != plist.end() && it->doc_id == doc_id) {
            it->tf = kv.second;
        } else {
            plist.insert(it, Posting{doc_id, kv.second});
        }
    }
}

std::vector<BM25InvertedIndex::Hit> BM25InvertedIndex::search(
    const std::string& query,
    uint32_t top_k,
    const std::vector<uint8_t>* allowed_mask,
    const std::vector<uint8_t>* tombstones
) const {
    if (total_docs_ == 0 || top_k == 0) return {};

    auto q_tokens = tokenize(query);
    if (q_tokens.empty()) return {};

    double avgdl = static_cast<double>(total_terms_) / static_cast<double>(total_docs_);
    if (avgdl <= 0.0) avgdl = 1.0;

    std::unordered_map<uint32_t, double> scores;
    for (const auto& qt : q_tokens) {
        auto pit = postings_.find(qt);
        if (pit == postings_.end()) continue;

        uint64_t df = 0;
        for (const auto& post : pit->second) {
            if (post.doc_id < active_.size() && active_[post.doc_id] &&
                (!tombstones || post.doc_id >= tombstones->size() || !(*tombstones)[post.doc_id])) {
                ++df;
            }
        }
        if (df == 0) continue;

        double idf = std::log((static_cast<double>(total_docs_) - static_cast<double>(df) + 0.5) /
                              (static_cast<double>(df) + 0.5) + 1.0);

        for (const auto& post : pit->second) {
            uint32_t id = post.doc_id;
            if (id >= active_.size() || !active_[id]) continue;
            if (tombstones && id < tombstones->size() && (*tombstones)[id]) continue;
            if (allowed_mask && (id >= allowed_mask->size() || (*allowed_mask)[id] == 0)) continue;

            double dl = static_cast<double>(doc_lengths_[id]);
            double tf = static_cast<double>(post.tf);
            double numer = tf * (k1_ + 1.0);
            double denom = tf + k1_ * (1.0 - b_ + b_ * (dl / avgdl));
            scores[id] += idf * (numer / denom);
        }
    }

    std::vector<Hit> hits;
    hits.reserve(scores.size());
    for (const auto& kv : scores) {
        hits.push_back(Hit{kv.first, static_cast<float>(kv.second)});
    }
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
        return a.score > b.score;
    });
    if (hits.size() > top_k) hits.resize(top_k);
    return hits;
}

}  // namespace bitvecdb
