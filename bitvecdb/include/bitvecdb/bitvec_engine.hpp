#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "bitvecdb/bitemporal_graph.hpp"
#include "bitvecdb/bm25.hpp"
#include "bitvecdb/common.hpp"
#include "bitvecdb/hnsw_acorn.hpp"
#include "bitvecdb/metadata_index.hpp"
#include "bitvecdb/snapshot.hpp"
#include "bitvecdb/vfs.hpp"
#include "bitvecdb/wal.hpp"

namespace bitvecdb {

struct EngineConfig {
    std::string data_dir;
    uint32_t dim = 768;
    SyncPolicy sync_policy = SyncPolicy::FSYNC_EACH;
    HNSWConfig hnsw;
    double bm25_k1 = 1.5;
    double bm25_b = 0.75;
    bool use_coarse_lock_baseline = false; // Optional toggle for Benchmark E11 (MVCC vs shared_mutex)
};

// Immutable MVCC snapshot state read lock-free by concurrent queries.
struct EngineState {
    uint32_t dim = 0;
    std::unordered_map<std::string, uint32_t> ext_to_id;
    std::vector<std::string> id_to_ext;
    std::vector<std::string> texts;
    MetadataIndex metadata;
    HNSWAcornIndex hnsw;
    BM25InvertedIndex bm25;
    BiTemporalGraph graph;
    uint64_t last_lsn = 0;

    explicit EngineState(const EngineConfig& cfg);
};

class BitVecEngine {
public:
    explicit BitVecEngine(EngineConfig cfg, std::shared_ptr<IVFS> vfs = std::make_shared<PosixVFS>());

    // Recover from existing snapshot + WAL inside `cfg.data_dir`.
    WAL::ReplayStats recover();

    // Mutations (WAL-logged + MVCC snapshot publish).
    uint64_t upsert_document(const DocumentInput& doc);
    uint64_t upsert_batch(const std::vector<DocumentInput>& docs);
    uint64_t delete_document(const std::string& ext_id);
    uint64_t upsert_edge(const EdgeRecord& edge);
    uint64_t upsert_edges_batch(const std::vector<EdgeRecord>& edges);

    // Atomic checkpoint + WAL compaction.
    bool checkpoint();

    // Read queries (lock-free MVCC snapshot read unless use_coarse_lock_baseline == true).
    std::vector<ScoredDoc> search_dense(
        const std::vector<float>& query,
        const MetadataFilter& filter,
        uint32_t top_k,
        SearchStats& out_stats,
        HNSWAcornIndex::ForcedMode forced_mode = HNSWAcornIndex::ForcedMode::AUTO_ROUTER
    ) const;

    std::vector<ScoredDoc> search_bm25(
        const std::string& query,
        const MetadataFilter& filter,
        uint32_t top_k
    ) const;

    std::vector<ScoredDoc> search_hybrid(
        const std::vector<float>& query_vec,
        const std::string& query_text,
        const MetadataFilter& filter,
        uint32_t top_k,
        uint32_t rrf_k,
        SearchStats& out_stats,
        const std::vector<std::string>& extra_entity_expansion_field_values = {}
    ) const;

    std::vector<GraphNeighbor> traverse_graph(
        const std::string& start_node,
        int64_t as_of_ts,
        uint32_t max_hops = 2,
        uint32_t limit = 25
    ) const;

    uint64_t graph_degree(const std::string& node_id, int64_t as_of_ts) const;

    // Telemetry & diagnostics
    struct EngineStats {
        uint64_t active_docs = 0;
        uint64_t total_slots = 0;
        uint64_t graph_nodes = 0;
        uint64_t graph_edges = 0;
        uint64_t last_lsn = 0;
        uint32_t dim = 0;
        bool avx2_enabled = false;
    };
    EngineStats stats() const;
    std::vector<std::string> active_ext_ids() const;
    bool get_document(const std::string& ext_id, DocumentInput& out) const;

private:
    EngineConfig cfg_;
    std::shared_ptr<IVFS> vfs_;
    std::unique_ptr<WAL> wal_;
    std::unique_ptr<SnapshotManager> snapshot_mgr_;

    std::mutex write_mutex_;
    mutable std::shared_mutex coarse_rw_mutex_;

    // Live mutable working state owned by writer, cloned/published cleanly to MVCC readers
    std::shared_ptr<EngineState> live_state_;
    std::shared_ptr<const EngineState> published_snapshot_;

    std::shared_ptr<const EngineState> acquire_reader_snapshot() const;
    void apply_doc_to_state(EngineState& st, const DocumentInput& doc, uint64_t lsn);
    void apply_delete_to_state(EngineState& st, const std::string& ext_id, uint64_t lsn);
    void publish_snapshot();
};

}  // namespace bitvecdb
