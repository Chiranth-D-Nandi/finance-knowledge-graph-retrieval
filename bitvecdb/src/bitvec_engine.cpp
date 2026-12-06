#include "bitvecdb/bitvec_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <unordered_map>

namespace bitvecdb {

EngineState::EngineState(const EngineConfig& cfg)
    : dim(cfg.dim), hnsw(cfg.hnsw), bm25(cfg.bm25_k1, cfg.bm25_b) {
    hnsw.configure(cfg.dim, cfg.hnsw);
}

BitVecEngine::BitVecEngine(EngineConfig cfg, std::shared_ptr<IVFS> vfs)
    : cfg_(std::move(cfg)), vfs_(std::move(vfs)) {
    if (!cfg_.data_dir.empty()) {
        vfs_->mkdir_p(cfg_.data_dir);
    }
    std::string wal_path = cfg_.data_dir.empty() ? "bitvec.wal" : (cfg_.data_dir + "/bitvec.wal");
    wal_ = std::make_unique<WAL>(vfs_, wal_path, cfg_.sync_policy);
    snapshot_mgr_ = std::make_unique<SnapshotManager>(vfs_, cfg_.data_dir);

    live_state_ = std::make_shared<EngineState>(cfg_);
    published_snapshot_ = std::make_shared<EngineState>(cfg_);
}

std::shared_ptr<const EngineState> BitVecEngine::acquire_reader_snapshot() const {
    return std::atomic_load(&published_snapshot_);
}

void BitVecEngine::publish_snapshot() {
    if (cfg_.use_coarse_lock_baseline) {
        std::unique_lock<std::shared_mutex> rw_lock(coarse_rw_mutex_);
        std::atomic_store(&published_snapshot_, std::shared_ptr<const EngineState>(live_state_));
        return;
    }
    // Deep-copy immutable snapshot so concurrent MVCC readers NEVER block or race with writers
    auto snap = std::make_shared<EngineState>(cfg_);
    snap->dim = live_state_->dim;
    snap->ext_to_id = live_state_->ext_to_id;
    snap->id_to_ext = live_state_->id_to_ext;
    snap->texts = live_state_->texts;
    snap->metadata = live_state_->metadata;
    snap->bm25 = live_state_->bm25;
    snap->graph = live_state_->graph;
    snap->last_lsn = live_state_->last_lsn;
    // Clone HNSW arena + graph cleanly
    snap->hnsw.configure(live_state_->dim, cfg_.hnsw);
    for (uint32_t id = 0; id < live_state_->id_to_ext.size(); ++id) {
        if (!live_state_->hnsw.is_deleted(id)) {
            snap->hnsw.add_or_update(id, live_state_->hnsw.arena().get(id), live_state_->dim);
        } else {
            snap->hnsw.mark_deleted(id);
        }
    }
    std::atomic_store(&published_snapshot_, std::shared_ptr<const EngineState>(std::move(snap)));
}

void BitVecEngine::apply_doc_to_state(EngineState& st, const DocumentInput& doc, uint64_t lsn) {
    uint32_t doc_id = 0;
    auto it = st.ext_to_id.find(doc.ext_id);
    if (it != st.ext_to_id.end()) {
        doc_id = it->second;
    } else {
        doc_id = static_cast<uint32_t>(st.id_to_ext.size());
        st.ext_to_id[doc.ext_id] = doc_id;
        st.id_to_ext.push_back(doc.ext_id);
        st.texts.push_back("");
    }
    st.texts[doc_id] = doc.text;
    st.metadata.upsert(doc_id, doc.metadata);
    if (!doc.vector.empty()) {
        if (st.dim == 0) {
            st.dim = static_cast<uint32_t>(doc.vector.size());
            st.hnsw.configure(st.dim, cfg_.hnsw);
        }
        st.hnsw.add_or_update(doc_id, doc.vector.data(), doc.vector.size());
    }
    if (!doc.text.empty()) {
        st.bm25.index_document(doc_id, doc.text);
    }
    st.last_lsn = lsn;
}

void BitVecEngine::apply_delete_to_state(EngineState& st, const std::string& ext_id, uint64_t lsn) {
    auto it = st.ext_to_id.find(ext_id);
    if (it == st.ext_to_id.end()) {
        st.last_lsn = lsn;
        return;
    }
    uint32_t doc_id = it->second;
    st.hnsw.mark_deleted(doc_id);
    st.metadata.remove(doc_id);
    st.bm25.remove_document(doc_id);
    st.texts[doc_id].clear();
    st.last_lsn = lsn;
}

WAL::ReplayStats BitVecEngine::recover() {
    std::lock_guard<std::mutex> wlock(write_mutex_);
    auto fresh = std::make_shared<EngineState>(cfg_);

    uint64_t snap_lsn = 0;
    SnapshotData snap;
    if (snapshot_mgr_->load(snap)) {
        if (snap.dim > 0) {
            cfg_.dim = snap.dim;
            fresh->dim = snap.dim;
            fresh->hnsw.configure(snap.dim, cfg_.hnsw);
        }
        for (const auto& doc : snap.docs) {
            apply_doc_to_state(*fresh, doc, snap.checkpoint_lsn);
        }
        for (const auto& edge : snap.edges) {
            fresh->graph.upsert_edge(edge);
        }
        fresh->last_lsn = snap.checkpoint_lsn;
        snap_lsn = snap.checkpoint_lsn;
    }

    auto replay_stats = wal_->replay(snap_lsn, [&](const WALRecord& rec) {
        if (rec.type == WALRecordType::PUT_DOC) {
            DocumentInput doc;
            if (WAL::decode_put_doc(rec.payload, doc)) {
                apply_doc_to_state(*fresh, doc, rec.lsn);
            }
        } else if (rec.type == WALRecordType::DELETE_DOC) {
            std::string ext_id;
            if (WAL::decode_delete_doc(rec.payload, ext_id)) {
                apply_delete_to_state(*fresh, ext_id, rec.lsn);
            }
        } else if (rec.type == WALRecordType::PUT_EDGE) {
            EdgeRecord edge;
            if (WAL::decode_put_edge(rec.payload, edge)) {
                fresh->graph.upsert_edge(edge);
                fresh->last_lsn = rec.lsn;
            }
        }
    });

    wal_->set_next_lsn(std::max(snap_lsn, replay_stats.last_valid_lsn) + 1);
    live_state_ = fresh;
    // Publish directly as initial snapshot (both live and published share nothing until next mutation)
    if (cfg_.use_coarse_lock_baseline) {
        std::unique_lock<std::shared_mutex> rw(coarse_rw_mutex_);
        std::atomic_store(&published_snapshot_, std::shared_ptr<const EngineState>(live_state_));
    } else {
        publish_snapshot();
    }
    return replay_stats;
}

uint64_t BitVecEngine::upsert_document(const DocumentInput& doc) {
    std::lock_guard<std::mutex> wlock(write_mutex_);
    uint64_t lsn = wal_->append(WALRecordType::PUT_DOC, WAL::encode_put_doc(doc));
    if (cfg_.use_coarse_lock_baseline) {
        std::unique_lock<std::shared_mutex> rw(coarse_rw_mutex_);
        apply_doc_to_state(*live_state_, doc, lsn);
        std::atomic_store(&published_snapshot_, std::shared_ptr<const EngineState>(live_state_));
    } else {
        apply_doc_to_state(*live_state_, doc, lsn);
        publish_snapshot();
    }
    return lsn;
}

uint64_t BitVecEngine::upsert_batch(const std::vector<DocumentInput>& docs) {
    if (docs.empty()) return live_state_->last_lsn;
    std::lock_guard<std::mutex> wlock(write_mutex_);
    uint64_t last_lsn = live_state_->last_lsn;
    if (cfg_.use_coarse_lock_baseline) {
        std::unique_lock<std::shared_mutex> rw(coarse_rw_mutex_);
        for (const auto& d : docs) {
            last_lsn = wal_->append(WALRecordType::PUT_DOC, WAL::encode_put_doc(d));
            apply_doc_to_state(*live_state_, d, last_lsn);
        }
        wal_->sync();
        std::atomic_store(&published_snapshot_, std::shared_ptr<const EngineState>(live_state_));
    } else {
        for (const auto& d : docs) {
            last_lsn = wal_->append(WALRecordType::PUT_DOC, WAL::encode_put_doc(d));
            apply_doc_to_state(*live_state_, d, last_lsn);
        }
        wal_->sync();
        publish_snapshot();
    }
    return last_lsn;
}

uint64_t BitVecEngine::delete_document(const std::string& ext_id) {
    std::lock_guard<std::mutex> wlock(write_mutex_);
    uint64_t lsn = wal_->append(WALRecordType::DELETE_DOC, WAL::encode_delete_doc(ext_id));
    if (cfg_.use_coarse_lock_baseline) {
        std::unique_lock<std::shared_mutex> rw(coarse_rw_mutex_);
        apply_delete_to_state(*live_state_, ext_id, lsn);
        std::atomic_store(&published_snapshot_, std::shared_ptr<const EngineState>(live_state_));
    } else {
        apply_delete_to_state(*live_state_, ext_id, lsn);
        publish_snapshot();
    }
    return lsn;
}

uint64_t BitVecEngine::upsert_edge(const EdgeRecord& edge) {
    std::lock_guard<std::mutex> wlock(write_mutex_);
    uint64_t lsn = wal_->append(WALRecordType::PUT_EDGE, WAL::encode_put_edge(edge));
    if (cfg_.use_coarse_lock_baseline) {
        std::unique_lock<std::shared_mutex> rw(coarse_rw_mutex_);
        live_state_->graph.upsert_edge(edge);
        live_state_->last_lsn = lsn;
        std::atomic_store(&published_snapshot_, std::shared_ptr<const EngineState>(live_state_));
    } else {
        live_state_->graph.upsert_edge(edge);
        live_state_->last_lsn = lsn;
        publish_snapshot();
    }
    return lsn;
}

uint64_t BitVecEngine::upsert_edges_batch(const std::vector<EdgeRecord>& edges) {
    if (edges.empty()) return live_state_->last_lsn;
    std::lock_guard<std::mutex> wlock(write_mutex_);
    uint64_t last_lsn = live_state_->last_lsn;
    for (const auto& e : edges) {
        last_lsn = wal_->append(WALRecordType::PUT_EDGE, WAL::encode_put_edge(e));
        live_state_->graph.upsert_edge(e);
        live_state_->last_lsn = last_lsn;
    }
    wal_->sync();
    publish_snapshot();
    return last_lsn;
}

bool BitVecEngine::checkpoint() {
    std::lock_guard<std::mutex> wlock(write_mutex_);
    wal_->sync();

    SnapshotData snap;
    snap.checkpoint_lsn = live_state_->last_lsn;
    snap.dim = live_state_->dim;
    for (uint32_t id = 0; id < live_state_->id_to_ext.size(); ++id) {
        if (live_state_->hnsw.is_deleted(id)) continue;
        DocumentInput doc;
        doc.ext_id = live_state_->id_to_ext[id];
        doc.text = live_state_->texts[id];
        doc.metadata = live_state_->metadata.get_record(id);
        const float* ptr = live_state_->hnsw.arena().get(id);
        doc.vector.assign(ptr, ptr + live_state_->dim);
        snap.docs.push_back(std::move(doc));
    }
    snap.edges = live_state_->graph.all_edges();

    if (!snapshot_mgr_->save(snap)) return false;
    wal_->reset_after_checkpoint(snap.checkpoint_lsn);
    return true;
}

std::vector<ScoredDoc> BitVecEngine::search_dense(
    const std::vector<float>& query,
    const MetadataFilter& filter,
    uint32_t top_k,
    SearchStats& out_stats,
    HNSWAcornIndex::ForcedMode forced_mode
) const {
    std::shared_lock<std::shared_mutex> rw_guard(coarse_rw_mutex_, std::defer_lock);
    if (cfg_.use_coarse_lock_baseline) rw_guard.lock();

    auto st = acquire_reader_snapshot();
    auto eval = st->metadata.evaluate(filter, st->hnsw.tombstones());
    auto raw_hits = st->hnsw.search(query.data(), query.size(), top_k, &eval, out_stats, forced_mode);

    std::vector<ScoredDoc> out;
    out.reserve(raw_hits.size());
    for (uint32_t rank = 0; rank < raw_hits.size(); ++rank) {
        const auto& h = raw_hits[rank];
        ScoredDoc sd;
        sd.ext_id = st->id_to_ext[h.doc_id];
        sd.score = h.score;
        sd.metadata = st->metadata.get_record(h.doc_id);
        sd.text = st->texts[h.doc_id];
        sd.component_ranks["dense"] = rank + 1;
        out.push_back(std::move(sd));
    }
    return out;
}

std::vector<ScoredDoc> BitVecEngine::search_bm25(
    const std::string& query,
    const MetadataFilter& filter,
    uint32_t top_k
) const {
    std::shared_lock<std::shared_mutex> rw_guard(coarse_rw_mutex_, std::defer_lock);
    if (cfg_.use_coarse_lock_baseline) rw_guard.lock();

    auto st = acquire_reader_snapshot();
    auto eval = st->metadata.evaluate(filter, st->hnsw.tombstones());
    if (eval.matching_ids.empty()) return {};

    auto raw_hits = st->bm25.search(query, top_k, &eval.mask, &st->hnsw.tombstones());
    std::vector<ScoredDoc> out;
    out.reserve(raw_hits.size());
    for (uint32_t rank = 0; rank < raw_hits.size(); ++rank) {
        const auto& h = raw_hits[rank];
        ScoredDoc sd;
        sd.ext_id = st->id_to_ext[h.doc_id];
        sd.score = h.score;
        sd.metadata = st->metadata.get_record(h.doc_id);
        sd.text = st->texts[h.doc_id];
        sd.component_ranks["bm25"] = rank + 1;
        out.push_back(std::move(sd));
    }
    return out;
}

std::vector<ScoredDoc> BitVecEngine::search_hybrid(
    const std::vector<float>& query_vec,
    const std::string& query_text,
    const MetadataFilter& filter,
    uint32_t top_k,
    uint32_t rrf_k,
    SearchStats& out_stats,
    const std::vector<std::string>& extra_entity_expansion_field_values
) const {
    auto t0 = std::chrono::steady_clock::now();
    std::shared_lock<std::shared_mutex> rw_guard(coarse_rw_mutex_, std::defer_lock);
    if (cfg_.use_coarse_lock_baseline) rw_guard.lock();

    auto st = acquire_reader_snapshot();
    auto eval = st->metadata.evaluate(filter, st->hnsw.tombstones());

    std::unordered_map<uint32_t, double> rrf_scores;
    std::unordered_map<uint32_t, std::unordered_map<std::string, uint32_t>> ranks;

    if (!eval.matching_ids.empty()) {
        auto dense_hits = st->hnsw.search(
            query_vec.data(), query_vec.size(), std::max<uint32_t>(top_k, 100), &eval, out_stats
        );
        for (uint32_t i = 0; i < dense_hits.size(); ++i) {
            uint32_t id = dense_hits[i].doc_id;
            rrf_scores[id] += 1.0 / static_cast<double>(rrf_k + i + 1);
            ranks[id]["dense"] = i + 1;
        }

        if (!query_text.empty()) {
            auto bm25_hits = st->bm25.search(
                query_text, std::max<uint32_t>(top_k, 100), &eval.mask, &st->hnsw.tombstones()
            );
            for (uint32_t i = 0; i < bm25_hits.size(); ++i) {
                uint32_t id = bm25_hits[i].doc_id;
                rrf_scores[id] += 1.0 / static_cast<double>(rrf_k + i + 1);
                ranks[id]["bm25"] = i + 1;
            }
        }
    }
    (void)extra_entity_expansion_field_values;

    std::vector<std::pair<uint32_t, double>> sorted;
    sorted.reserve(rrf_scores.size());
    for (const auto& kv : rrf_scores) sorted.push_back(kv);
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });
    if (sorted.size() > top_k) sorted.resize(top_k);

    std::vector<ScoredDoc> out;
    out.reserve(sorted.size());
    for (const auto& [id, score] : sorted) {
        ScoredDoc sd;
        sd.ext_id = st->id_to_ext[id];
        sd.score = static_cast<float>(score);
        sd.metadata = st->metadata.get_record(id);
        sd.text = st->texts[id];
        sd.component_ranks = ranks[id];
        out.push_back(std::move(sd));
    }

    auto t1 = std::chrono::steady_clock::now();
    out_stats.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return out;
}

std::vector<GraphNeighbor> BitVecEngine::traverse_graph(
    const std::string& start_node,
    int64_t as_of_ts,
    uint32_t max_hops,
    uint32_t limit
) const {
    std::shared_lock<std::shared_mutex> rw_guard(coarse_rw_mutex_, std::defer_lock);
    if (cfg_.use_coarse_lock_baseline) rw_guard.lock();

    auto st = acquire_reader_snapshot();
    return st->graph.traverse(start_node, as_of_ts, max_hops, limit, true);
}

uint64_t BitVecEngine::graph_degree(const std::string& node_id, int64_t as_of_ts) const {
    std::shared_lock<std::shared_mutex> rw_guard(coarse_rw_mutex_, std::defer_lock);
    if (cfg_.use_coarse_lock_baseline) rw_guard.lock();

    auto st = acquire_reader_snapshot();
    return st->graph.degree(node_id, as_of_ts);
}

BitVecEngine::EngineStats BitVecEngine::stats() const {
    auto st = acquire_reader_snapshot();
    EngineStats es;
    es.active_docs = st->metadata.active_count(st->hnsw.tombstones());
    es.total_slots = st->id_to_ext.size();
    es.graph_nodes = st->graph.node_count();
    es.graph_edges = st->graph.edge_count();
    es.last_lsn = st->last_lsn;
    es.dim = st->dim;
    es.avx2_enabled = avx2_supported_at_compile_time();
    return es;
}

std::vector<std::string> BitVecEngine::active_ext_ids() const {
    auto st = acquire_reader_snapshot();
    std::vector<std::string> ids;
    for (uint32_t id = 0; id < st->id_to_ext.size(); ++id) {
        if (!st->hnsw.is_deleted(id)) ids.push_back(st->id_to_ext[id]);
    }
    return ids;
}

bool BitVecEngine::get_document(const std::string& ext_id, DocumentInput& out) const {
    auto st = acquire_reader_snapshot();
    auto it = st->ext_to_id.find(ext_id);
    if (it == st->ext_to_id.end()) return false;
    uint32_t id = it->second;
    if (st->hnsw.is_deleted(id)) return false;

    out.ext_id = ext_id;
    out.text = st->texts[id];
    out.metadata = st->metadata.get_record(id);
    const float* ptr = st->hnsw.arena().get(id);
    out.vector.assign(ptr, ptr + st->dim);
    return true;
}

}  // namespace bitvecdb
