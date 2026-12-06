#include "bitvecdb/metadata_index.hpp"

#include <algorithm>
#include <unordered_set>

namespace bitvecdb {

namespace {

inline void insert_sorted_unique(std::vector<uint32_t>& vec, uint32_t id) {
    auto it = std::lower_bound(vec.begin(), vec.end(), id);
    if (it == vec.end() || *it != id) {
        vec.insert(it, id);
    }
}

inline void erase_sorted(std::vector<uint32_t>& vec, uint32_t id) {
    auto it = std::lower_bound(vec.begin(), vec.end(), id);
    if (it != vec.end() && *it == id) {
        vec.erase(it);
    }
}

std::vector<uint32_t> intersect_sorted(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    std::vector<uint32_t> out;
    out.reserve(std::min(a.size(), b.size()));
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            out.push_back(a[i]);
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return out;
}

}  // namespace

void MetadataIndex::clear() {
    records_.clear();
    present_.clear();
    str_inv_.clear();
    set_inv_.clear();
    int_sorted_.clear();
    int_dirty_.clear();
}

void MetadataIndex::ensure_capacity(uint32_t doc_id) {
    if (doc_id >= records_.size()) {
        records_.resize(doc_id + 1);
        present_.resize(doc_id + 1, 0);
    }
}

void MetadataIndex::remove(uint32_t doc_id) {
    if (doc_id >= present_.size() || !present_[doc_id]) return;
    const auto& old = records_[doc_id];
    for (const auto& kv : old.str_fields) {
        auto fit = str_inv_.find(kv.first);
        if (fit != str_inv_.end()) {
            auto vit = fit->second.find(kv.second);
            if (vit != fit->second.end()) erase_sorted(vit->second, doc_id);
        }
    }
    for (const auto& kv : old.set_fields) {
        auto fit = set_inv_.find(kv.first);
        if (fit != set_inv_.end()) {
            for (const auto& item : kv.second) {
                auto vit = fit->second.find(item);
                if (vit != fit->second.end()) erase_sorted(vit->second, doc_id);
            }
        }
    }
    for (const auto& kv : old.int_fields) {
        int_dirty_[kv.first] = true;
    }
    records_[doc_id] = MetadataRecord{};
    present_[doc_id] = 0;
}

void MetadataIndex::upsert(uint32_t doc_id, const MetadataRecord& rec) {
    ensure_capacity(doc_id);
    if (present_[doc_id]) {
        remove(doc_id);
    }
    records_[doc_id] = rec;
    present_[doc_id] = 1;

    for (const auto& kv : rec.str_fields) {
        insert_sorted_unique(str_inv_[kv.first][kv.second], doc_id);
    }
    for (const auto& kv : rec.set_fields) {
        for (const auto& item : kv.second) {
            insert_sorted_unique(set_inv_[kv.first][item], doc_id);
        }
    }
    for (const auto& kv : rec.int_fields) {
        int_sorted_[kv.first].emplace_back(kv.second, doc_id);
        int_dirty_[kv.first] = true;
    }
}

void MetadataIndex::ensure_int_sorted(const std::string& field) const {
    auto dit = int_dirty_.find(field);
    if (dit == int_dirty_.end() || !dit->second) return;

    // Rebuild cleanly from present_ records for this field to avoid stale entries from updates/deletes
    auto& vec = int_sorted_[field];
    vec.clear();
    for (uint32_t id = 0; id < records_.size(); ++id) {
        if (!present_[id]) continue;
        auto it = records_[id].int_fields.find(field);
        if (it != records_[id].int_fields.end()) {
            vec.emplace_back(it->second, id);
        }
    }
    std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });
    int_dirty_[field] = false;
}

std::vector<uint32_t> MetadataIndex::eval_int_pred(
    const IntPredicate& p,
    const std::vector<uint8_t>& tombstones
) const {
    auto it = int_sorted_.find(p.field);
    if (it == int_sorted_.end()) return {};
    ensure_int_sorted(p.field);
    const auto& arr = it->second;

    size_t lo = 0;
    size_t hi = arr.size();

    if (p.op == FilterOp::EQ) {
        auto l = std::lower_bound(arr.begin(), arr.end(), std::make_pair(p.val1, uint32_t{0}),
                                  [](const auto& a, const auto& b) { return a.first < b.first; });
        auto r = std::upper_bound(arr.begin(), arr.end(), std::make_pair(p.val1, UINT32_MAX),
                                  [](const auto& a, const auto& b) { return a.first < b.first; });
        lo = static_cast<size_t>(l - arr.begin());
        hi = static_cast<size_t>(r - arr.begin());
    } else if (p.op == FilterOp::LE) {
        auto r = std::upper_bound(arr.begin(), arr.end(), std::make_pair(p.val1, UINT32_MAX),
                                  [](const auto& a, const auto& b) { return a.first < b.first; });
        hi = static_cast<size_t>(r - arr.begin());
    } else if (p.op == FilterOp::GE) {
        auto l = std::lower_bound(arr.begin(), arr.end(), std::make_pair(p.val1, uint32_t{0}),
                                  [](const auto& a, const auto& b) { return a.first < b.first; });
        lo = static_cast<size_t>(l - arr.begin());
    } else if (p.op == FilterOp::BETWEEN) {
        auto l = std::lower_bound(arr.begin(), arr.end(), std::make_pair(p.val1, uint32_t{0}),
                                  [](const auto& a, const auto& b) { return a.first < b.first; });
        auto r = std::upper_bound(arr.begin(), arr.end(), std::make_pair(p.val2, UINT32_MAX),
                                  [](const auto& a, const auto& b) { return a.first < b.first; });
        lo = static_cast<size_t>(l - arr.begin());
        hi = static_cast<size_t>(r - arr.begin());
    }

    std::vector<uint32_t> out;
    out.reserve(hi - lo);
    for (size_t i = lo; i < hi; ++i) {
        uint32_t id = arr[i].second;
        if (id < tombstones.size() && tombstones[id]) continue;
        out.push_back(id);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<uint32_t> MetadataIndex::eval_str_pred(
    const StrPredicate& p,
    bool is_set,
    const std::vector<uint8_t>& tombstones
) const {
    const auto& inv = is_set ? set_inv_ : str_inv_;
    auto fit = inv.find(p.field);
    if (fit == inv.end() || p.values.empty()) return {};

    std::vector<uint32_t> out;
    if (p.values.size() == 1) {
        auto vit = fit->second.find(p.values[0]);
        if (vit == fit->second.end()) return {};
        out.reserve(vit->second.size());
        for (uint32_t id : vit->second) {
            if (id < tombstones.size() && tombstones[id]) continue;
            out.push_back(id);
        }
        return out;
    }

    // Union over multiple allowed values (e.g., IN_SET)
    std::unordered_set<uint32_t> seen;
    for (const auto& val : p.values) {
        auto vit = fit->second.find(val);
        if (vit == fit->second.end()) continue;
        for (uint32_t id : vit->second) {
            if (id < tombstones.size() && tombstones[id]) continue;
            if (seen.insert(id).second) out.push_back(id);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

uint64_t MetadataIndex::active_count(const std::vector<uint8_t>& tombstones) const {
    uint64_t cnt = 0;
    for (uint32_t id = 0; id < present_.size(); ++id) {
        if (present_[id] && (id >= tombstones.size() || !tombstones[id])) {
            ++cnt;
        }
    }
    return cnt;
}

MetadataIndex::FilterEvaluation MetadataIndex::evaluate(
    const MetadataFilter& filter,
    const std::vector<uint8_t>& tombstones
) const {
    FilterEvaluation ev;
    ev.active_docs = active_count(tombstones);
    ev.mask.assign(present_.size(), 0);

    if (ev.active_docs == 0) {
        ev.selectivity = 0.0;
        return ev;
    }

    if (filter.empty()) {
        ev.matching_ids.reserve(ev.active_docs);
        for (uint32_t id = 0; id < present_.size(); ++id) {
            if (present_[id] && (id >= tombstones.size() || !tombstones[id])) {
                ev.matching_ids.push_back(id);
                ev.mask[id] = 1;
            }
        }
        ev.selectivity = 1.0;
        return ev;
    }

    std::vector<std::vector<uint32_t>> lists;
    lists.reserve(filter.str_preds.size() + filter.set_preds.size() + filter.int_preds.size());

    for (const auto& sp : filter.str_preds) {
        lists.push_back(eval_str_pred(sp, false, tombstones));
        if (lists.back().empty()) {
            ev.selectivity = 0.0;
            return ev;
        }
    }
    for (const auto& sp : filter.set_preds) {
        lists.push_back(eval_str_pred(sp, true, tombstones));
        if (lists.back().empty()) {
            ev.selectivity = 0.0;
            return ev;
        }
    }
    for (const auto& ip : filter.int_preds) {
        lists.push_back(eval_int_pred(ip, tombstones));
        if (lists.back().empty()) {
            ev.selectivity = 0.0;
            return ev;
        }
    }

    // Intersect smallest-first for optimal cache efficiency
    std::sort(lists.begin(), lists.end(), [](const auto& a, const auto& b) {
        return a.size() < b.size();
    });

    std::vector<uint32_t> cur = std::move(lists[0]);
    for (size_t i = 1; i < lists.size() && !cur.empty(); ++i) {
        cur = intersect_sorted(cur, lists[i]);
    }

    for (uint32_t id : cur) {
        ev.mask[id] = 1;
    }
    ev.matching_ids = std::move(cur);
    ev.selectivity = static_cast<double>(ev.matching_ids.size()) / static_cast<double>(ev.active_docs);
    return ev;
}

double MetadataIndex::estimate_selectivity(
    const MetadataFilter& filter,
    const std::vector<uint8_t>& tombstones
) const {
    return evaluate(filter, tombstones).selectivity;
}

}  // namespace bitvecdb
