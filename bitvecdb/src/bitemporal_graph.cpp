#include "bitvecdb/bitemporal_graph.hpp"

#include <algorithm>
#include <queue>
#include <unordered_set>

namespace bitvecdb {

void BiTemporalGraph::clear() {
    out_edges_.clear();
    in_edges_.clear();
}

bool BiTemporalGraph::is_edge_valid_at(const EdgeRecord& e, int64_t as_of_ts) {
    if (e.recorded_at > as_of_ts) return false;
    if (e.valid_from > as_of_ts) return false;
    if (e.has_valid_to && e.valid_to <= as_of_ts) return false;
    return true;
}

void BiTemporalGraph::upsert_edge(const EdgeRecord& edge) {
    auto& outs = out_edges_[edge.src_id];
    bool replaced = false;
    for (auto& existing : outs) {
        if (existing.dst_id == edge.dst_id &&
            existing.edge_type == edge.edge_type &&
            existing.valid_from == edge.valid_from) {
            existing = edge;
            replaced = true;
            break;
        }
    }
    if (!replaced) {
        outs.push_back(edge);
    }

    auto& ins = in_edges_[edge.dst_id];
    bool in_replaced = false;
    for (auto& existing : ins) {
        if (existing.src_id == edge.src_id &&
            existing.edge_type == edge.edge_type &&
            existing.valid_from == edge.valid_from) {
            existing = edge;
            in_replaced = true;
            break;
        }
    }
    if (!in_replaced) {
        ins.push_back(edge);
    }
}

void BiTemporalGraph::remove_edges_for_src_dst(const std::string& src_id, const std::string& dst_id) {
    auto oit = out_edges_.find(src_id);
    if (oit != out_edges_.end()) {
        auto& vec = oit->second;
        vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const EdgeRecord& e) {
            return e.dst_id == dst_id;
        }), vec.end());
    }
    auto iit = in_edges_.find(dst_id);
    if (iit != in_edges_.end()) {
        auto& vec = iit->second;
        vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const EdgeRecord& e) {
            return e.src_id == src_id;
        }), vec.end());
    }
}

uint64_t BiTemporalGraph::degree(const std::string& node_id, int64_t as_of_ts) const {
    uint64_t deg = 0;
    auto oit = out_edges_.find(node_id);
    if (oit != out_edges_.end()) {
        for (const auto& e : oit->second) {
            if (is_edge_valid_at(e, as_of_ts)) ++deg;
        }
    }
    auto iit = in_edges_.find(node_id);
    if (iit != in_edges_.end()) {
        for (const auto& e : iit->second) {
            if (is_edge_valid_at(e, as_of_ts)) ++deg;
        }
    }
    return deg;
}

std::vector<GraphNeighbor> BiTemporalGraph::traverse(
    const std::string& start_node,
    int64_t as_of_ts,
    uint32_t max_hops,
    uint32_t limit,
    bool allow_reverse_on_shared_hubs
) const {
    if (max_hops == 0 || limit == 0) return {};

    struct QueueEntry {
        std::string node_id;
        uint32_t hop;
        std::string via_type;
    };

    std::queue<QueueEntry> q;
    std::unordered_set<std::string> visited;
    visited.insert(start_node);
    q.push(QueueEntry{start_node, 0, ""});

    std::unordered_map<std::string, GraphNeighbor> best;

    while (!q.empty()) {
        QueueEntry cur = std::move(q.front());
        q.pop();
        if (cur.hop >= max_hops) continue;

        auto oit = out_edges_.find(cur.node_id);
        if (oit != out_edges_.end()) {
            for (const auto& e : oit->second) {
                if (!is_edge_valid_at(e, as_of_ts)) continue;
                if (visited.insert(e.dst_id).second) {
                    GraphNeighbor gn{
                        e.dst_id,
                        e.edge_type,
                        cur.hop + 1,
                        e.weight,
                        e.valid_from,
                        e.recorded_at,
                    };
                    best[e.dst_id] = gn;
                    q.push(QueueEntry{e.dst_id, cur.hop + 1, e.edge_type});
                }
            }
        }

        // Optional reverse traversal across shared non-root hub nodes (e.g., node_A -> hub <- node_B)
        if (allow_reverse_on_shared_hubs && cur.hop >= 1) {
            auto iit = in_edges_.find(cur.node_id);
            if (iit != in_edges_.end()) {
                for (const auto& e : iit->second) {
                    if (!is_edge_valid_at(e, as_of_ts)) continue;
                    if (visited.insert(e.src_id).second) {
                        GraphNeighbor gn{
                            e.src_id,
                            std::string("shared_") + e.edge_type,
                            cur.hop + 1,
                            e.weight * 0.75,
                            e.valid_from,
                            e.recorded_at,
                        };
                        best[e.src_id] = gn;
                        q.push(QueueEntry{e.src_id, cur.hop + 1, e.edge_type});
                    }
                }
            }
        }
    }

    std::vector<GraphNeighbor> out;
    out.reserve(best.size());
    for (auto& kv : best) {
        out.push_back(std::move(kv.second));
    }
    std::sort(out.begin(), out.end(), [](const GraphNeighbor& a, const GraphNeighbor& b) {
        if (a.hop != b.hop) return a.hop < b.hop;
        if (a.weight != b.weight) return a.weight > b.weight;
        return a.node_id < b.node_id;
    });
    if (out.size() > limit) out.resize(limit);
    return out;
}

uint64_t BiTemporalGraph::edge_count() const {
    uint64_t total = 0;
    for (const auto& kv : out_edges_) total += kv.second.size();
    return total;
}

uint64_t BiTemporalGraph::node_count() const {
    std::unordered_set<std::string> nodes;
    for (const auto& kv : out_edges_) {
        nodes.insert(kv.first);
        for (const auto& e : kv.second) nodes.insert(e.dst_id);
    }
    return nodes.size();
}

std::vector<EdgeRecord> BiTemporalGraph::all_edges() const {
    std::vector<EdgeRecord> res;
    for (const auto& kv : out_edges_) {
        res.insert(res.end(), kv.second.begin(), kv.second.end());
    }
    return res;
}

}  // namespace bitvecdb
