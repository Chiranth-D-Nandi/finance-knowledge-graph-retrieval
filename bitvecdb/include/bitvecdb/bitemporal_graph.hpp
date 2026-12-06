#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "bitvecdb/common.hpp"

namespace bitvecdb {

// Generic directed/typed bi-temporal adjacency graph supporting PIT k-hop BFS.
class BiTemporalGraph {
public:
    void clear();
    void upsert_edge(const EdgeRecord& edge);
    void remove_edges_for_src_dst(const std::string& src_id, const std::string& dst_id);

    // Strictly enforces:
    //   recorded_at <= as_of_ts
    //   valid_from  <= as_of_ts
    //   (!has_valid_to || valid_to > as_of_ts)
    // Includes cycle detection across k-hop BFS and optional undirected traversal for shared hub types.
    std::vector<GraphNeighbor> traverse(
        const std::string& start_node,
        int64_t as_of_ts,
        uint32_t max_hops = 2,
        uint32_t limit = 25,
        bool allow_reverse_on_shared_hubs = true
    ) const;

    uint64_t degree(const std::string& node_id, int64_t as_of_ts) const;
    uint64_t edge_count() const;
    uint64_t node_count() const;
    std::vector<EdgeRecord> all_edges() const;

private:
    std::unordered_map<std::string, std::vector<EdgeRecord>> out_edges_;
    std::unordered_map<std::string, std::vector<EdgeRecord>> in_edges_;

    static bool is_edge_valid_at(const EdgeRecord& e, int64_t as_of_ts);
};

}  // namespace bitvecdb
