#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bitvecdb/bitvec_engine.hpp"

namespace py = pybind11;
using namespace bitvecdb;

namespace {

MetadataRecord dict_to_metadata(const py::dict& d) {
    MetadataRecord rec;
    if (d.contains("int_fields")) {
        for (auto item : d["int_fields"].cast<py::dict>()) {
            rec.int_fields[item.first.cast<std::string>()] = item.second.cast<int64_t>();
        }
    }
    if (d.contains("str_fields")) {
        for (auto item : d["str_fields"].cast<py::dict>()) {
            rec.str_fields[item.first.cast<std::string>()] = item.second.cast<std::string>();
        }
    }
    if (d.contains("set_fields")) {
        for (auto item : d["set_fields"].cast<py::dict>()) {
            rec.set_fields[item.first.cast<std::string>()] = item.second.cast<std::vector<std::string>>();
        }
    }
    return rec;
}

py::dict metadata_to_dict(const MetadataRecord& rec) {
    py::dict d;
    d["int_fields"] = rec.int_fields;
    d["str_fields"] = rec.str_fields;
    d["set_fields"] = rec.set_fields;
    return d;
}

FilterOp parse_op(const std::string& s) {
    if (s == "eq" || s == "==") return FilterOp::EQ;
    if (s == "le" || s == "<=") return FilterOp::LE;
    if (s == "ge" || s == ">=") return FilterOp::GE;
    if (s == "between") return FilterOp::BETWEEN;
    if (s == "in" || s == "in_set") return FilterOp::IN_SET;
    return FilterOp::EQ;
}

MetadataFilter dict_to_filter(const py::object& obj) {
    MetadataFilter flt;
    if (obj.is_none()) return flt;
    py::dict d = obj.cast<py::dict>();
    if (d.contains("int_preds")) {
        for (auto item : d["int_preds"].cast<py::list>()) {
            py::dict p = item.cast<py::dict>();
            IntPredicate ip;
            ip.field = p["field"].cast<std::string>();
            ip.op = parse_op(p["op"].cast<std::string>());
            ip.val1 = p["val1"].cast<int64_t>();
            ip.val2 = p.contains("val2") ? p["val2"].cast<int64_t>() : 0;
            flt.int_preds.push_back(std::move(ip));
        }
    }
    if (d.contains("str_preds")) {
        for (auto item : d["str_preds"].cast<py::list>()) {
            py::dict p = item.cast<py::dict>();
            StrPredicate sp;
            sp.field = p["field"].cast<std::string>();
            sp.op = parse_op(p.contains("op") ? p["op"].cast<std::string>() : "eq");
            if (p.contains("values")) {
                sp.values = p["values"].cast<std::vector<std::string>>();
            } else if (p.contains("value")) {
                sp.values.push_back(p["value"].cast<std::string>());
            }
            flt.str_preds.push_back(std::move(sp));
        }
    }
    if (d.contains("set_preds")) {
        for (auto item : d["set_preds"].cast<py::list>()) {
            py::dict p = item.cast<py::dict>();
            StrPredicate sp;
            sp.field = p["field"].cast<std::string>();
            sp.op = FilterOp::IN_SET;
            if (p.contains("values")) {
                sp.values = p["values"].cast<std::vector<std::string>>();
            } else if (p.contains("value")) {
                sp.values.push_back(p["value"].cast<std::string>());
            }
            flt.set_preds.push_back(std::move(sp));
        }
    }
    return flt;
}

py::list scored_docs_to_py(const std::vector<ScoredDoc>& docs) {
    py::list res;
    for (const auto& d : docs) {
        py::dict item;
        item["ext_id"] = d.ext_id;
        item["score"] = d.score;
        item["text"] = d.text;
        item["metadata"] = metadata_to_dict(d.metadata);
        item["component_ranks"] = d.component_ranks;
        res.append(item);
    }
    return res;
}

py::dict stats_to_py(const SearchStats& st) {
    py::dict d;
    d["strategy_used"] = std::string(routing_strategy_name(st.strategy_used));
    d["selectivity"] = st.selectivity;
    d["candidate_count"] = st.candidate_count;
    d["active_docs"] = st.active_docs;
    d["nodes_visited"] = st.nodes_visited;
    d["distance_computations"] = st.distance_computations;
    d["latency_us"] = st.latency_us;
    d["avx2_enabled"] = st.avx2_enabled;
    return d;
}

}  // namespace

PYBIND11_MODULE(_bitvecdb, m) {
    m.doc() = "BitVecDB: General-purpose C++17 WAL, ACORN-1 Filtered ANN, FANNS Router, BM25, and Bi-Temporal Graph Engine";

    py::class_<BitVecEngine>(m, "BitVecEngine")
        .def(py::init([](const std::string& data_dir,
                         uint32_t dim,
                         const std::string& sync_policy,
                         uint32_t hnsw_m,
                         uint32_t hnsw_ef_construction,
                         uint32_t hnsw_ef_search,
                         bool use_coarse_lock_baseline) {
            EngineConfig cfg;
            cfg.data_dir = data_dir;
            cfg.dim = dim;
            cfg.hnsw.M = hnsw_m;
            cfg.hnsw.ef_construction = hnsw_ef_construction;
            cfg.hnsw.ef_search = hnsw_ef_search;
            cfg.use_coarse_lock_baseline = use_coarse_lock_baseline;
            if (sync_policy == "group_commit") {
                cfg.sync_policy = SyncPolicy::GROUP_COMMIT;
            } else if (sync_policy == "none") {
                cfg.sync_policy = SyncPolicy::NONE;
            } else {
                cfg.sync_policy = SyncPolicy::FSYNC_EACH;
            }
            return std::make_unique<BitVecEngine>(cfg);
        }),
        py::arg("data_dir"),
        py::arg("dim") = 768,
        py::arg("sync_policy") = "group_commit",
        py::arg("hnsw_m") = 16,
        py::arg("hnsw_ef_construction") = 128,
        py::arg("hnsw_ef_search") = 64,
        py::arg("use_coarse_lock_baseline") = false)

        .def("recover", [](BitVecEngine& self) {
            WAL::ReplayStats st;
            {
                py::gil_scoped_release release;
                st = self.recover();
            }
            py::dict d;
            d["records_replayed"] = st.records_replayed;
            d["last_valid_lsn"] = st.last_valid_lsn;
            d["truncated_torn_tail"] = st.truncated_torn_tail;
            d["truncated_bytes"] = st.truncated_bytes;
            return d;
        })

        .def("upsert_document", [](BitVecEngine& self,
                                   const std::string& ext_id,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> vec,
                                   const std::string& text,
                                   const py::dict& metadata) {
            DocumentInput doc;
            doc.ext_id = ext_id;
            auto buf = vec.request();
            const float* ptr = static_cast<const float*>(buf.ptr);
            doc.vector.assign(ptr, ptr + buf.size);
            doc.text = text;
            doc.metadata = dict_to_metadata(metadata);
            py::gil_scoped_release release;
            return self.upsert_document(doc);
        }, py::arg("ext_id"), py::arg("vector"), py::arg("text"), py::arg("metadata") = py::dict())

        .def("upsert_batch", [](BitVecEngine& self, const py::list& items) {
            std::vector<DocumentInput> docs;
            docs.reserve(items.size());
            for (auto obj : items) {
                py::dict item = obj.cast<py::dict>();
                DocumentInput doc;
                doc.ext_id = item["ext_id"].cast<std::string>();
                auto vec = item["vector"].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
                auto buf = vec.request();
                const float* ptr = static_cast<const float*>(buf.ptr);
                doc.vector.assign(ptr, ptr + buf.size);
                doc.text = item.contains("text") ? item["text"].cast<std::string>() : "";
                if (item.contains("metadata")) {
                    doc.metadata = dict_to_metadata(item["metadata"].cast<py::dict>());
                }
                docs.push_back(std::move(doc));
            }
            py::gil_scoped_release release;
            return self.upsert_batch(docs);
        })

        .def("delete_document", [](BitVecEngine& self, const std::string& ext_id) {
            py::gil_scoped_release release;
            return self.delete_document(ext_id);
        })

        .def("upsert_edge", [](BitVecEngine& self,
                               const std::string& src_id,
                               const std::string& dst_id,
                               const std::string& edge_type,
                               double weight,
                               int64_t valid_from,
                               py::object valid_to,
                               int64_t recorded_at) {
            EdgeRecord e;
            e.src_id = src_id;
            e.dst_id = dst_id;
            e.edge_type = edge_type;
            e.weight = weight;
            e.valid_from = valid_from;
            if (!valid_to.is_none()) {
                e.valid_to = valid_to.cast<int64_t>();
                e.has_valid_to = true;
            }
            e.recorded_at = recorded_at;
            py::gil_scoped_release release;
            return self.upsert_edge(e);
        }, py::arg("src_id"), py::arg("dst_id"), py::arg("edge_type"), py::arg("weight") = 1.0,
           py::arg("valid_from") = 0, py::arg("valid_to") = py::none(), py::arg("recorded_at") = 0)

        .def("upsert_edges_batch", [](BitVecEngine& self, const py::list& items) {
            std::vector<EdgeRecord> edges;
            edges.reserve(items.size());
            for (auto obj : items) {
                py::dict item = obj.cast<py::dict>();
                EdgeRecord e;
                e.src_id = item["src_id"].cast<std::string>();
                e.dst_id = item["dst_id"].cast<std::string>();
                e.edge_type = item["edge_type"].cast<std::string>();
                e.weight = item.contains("weight") ? item["weight"].cast<double>() : 1.0;
                e.valid_from = item.contains("valid_from") ? item["valid_from"].cast<int64_t>() : 0;
                if (item.contains("valid_to") && !item["valid_to"].is_none()) {
                    e.valid_to = item["valid_to"].cast<int64_t>();
                    e.has_valid_to = true;
                }
                e.recorded_at = item.contains("recorded_at") ? item["recorded_at"].cast<int64_t>() : 0;
                edges.push_back(std::move(e));
            }
            py::gil_scoped_release release;
            return self.upsert_edges_batch(edges);
        })

        .def("checkpoint", [](BitVecEngine& self) {
            py::gil_scoped_release release;
            return self.checkpoint();
        })

        .def("search_dense", [](const BitVecEngine& self,
                                py::array_t<float, py::array::c_style | py::array::forcecast> query,
                                py::object filter,
                                uint32_t top_k,
                                const std::string& mode) {
            auto buf = query.request();
            const float* ptr = static_cast<const float*>(buf.ptr);
            std::vector<float> qvec(ptr, ptr + buf.size);
            MetadataFilter flt = dict_to_filter(filter);
            HNSWAcornIndex::ForcedMode fmode = HNSWAcornIndex::ForcedMode::AUTO_ROUTER;
            if (mode == "exact") fmode = HNSWAcornIndex::ForcedMode::FORCE_EXACT_SIMD;
            else if (mode == "naive_hnsw") fmode = HNSWAcornIndex::ForcedMode::FORCE_NAIVE_POSTFILTER;
            else if (mode == "acorn") fmode = HNSWAcornIndex::ForcedMode::FORCE_ACORN_1;

            SearchStats st;
            std::vector<ScoredDoc> hits;
            {
                py::gil_scoped_release release;
                hits = self.search_dense(qvec, flt, top_k, st, fmode);
            }
            return py::make_tuple(scored_docs_to_py(hits), stats_to_py(st));
        }, py::arg("query"), py::arg("filter") = py::none(), py::arg("top_k") = 10, py::arg("mode") = "auto")

        .def("search_bm25", [](const BitVecEngine& self,
                               const std::string& query,
                               py::object filter,
                               uint32_t top_k) {
            MetadataFilter flt = dict_to_filter(filter);
            std::vector<ScoredDoc> hits;
            {
                py::gil_scoped_release release;
                hits = self.search_bm25(query, flt, top_k);
            }
            return scored_docs_to_py(hits);
        }, py::arg("query"), py::arg("filter") = py::none(), py::arg("top_k") = 10)

        .def("search_hybrid", [](const BitVecEngine& self,
                                 py::array_t<float, py::array::c_style | py::array::forcecast> query_vec,
                                 const std::string& query_text,
                                 py::object filter,
                                 uint32_t top_k,
                                 uint32_t rrf_k) {
            auto buf = query_vec.request();
            const float* ptr = static_cast<const float*>(buf.ptr);
            std::vector<float> qvec(ptr, ptr + buf.size);
            MetadataFilter flt = dict_to_filter(filter);
            SearchStats st;
            std::vector<ScoredDoc> hits;
            {
                py::gil_scoped_release release;
                hits = self.search_hybrid(qvec, query_text, flt, top_k, rrf_k, st);
            }
            return py::make_tuple(scored_docs_to_py(hits), stats_to_py(st));
        }, py::arg("query_vec"), py::arg("query_text"), py::arg("filter") = py::none(), py::arg("top_k") = 10, py::arg("rrf_k") = 60)

        .def("traverse_graph", [](const BitVecEngine& self,
                                  const std::string& start_node,
                                  int64_t as_of_ts,
                                  uint32_t max_hops,
                                  uint32_t limit) {
            std::vector<GraphNeighbor> nbrs;
            {
                py::gil_scoped_release release;
                nbrs = self.traverse_graph(start_node, as_of_ts, max_hops, limit);
            }
            py::list res;
            for (const auto& n : nbrs) {
                py::dict item;
                item["node_id"] = n.node_id;
                item["edge_type"] = n.edge_type;
                item["hop"] = n.hop;
                item["weight"] = n.weight;
                item["valid_from"] = n.valid_from;
                item["recorded_at"] = n.recorded_at;
                res.append(item);
            }
            return res;
        }, py::arg("start_node"), py::arg("as_of_ts"), py::arg("max_hops") = 2, py::arg("limit") = 25)

        .def("graph_degree", &BitVecEngine::graph_degree, py::arg("node_id"), py::arg("as_of_ts"))

        .def("stats", [](const BitVecEngine& self) {
            auto es = self.stats();
            py::dict d;
            d["active_docs"] = es.active_docs;
            d["total_slots"] = es.total_slots;
            d["graph_nodes"] = es.graph_nodes;
            d["graph_edges"] = es.graph_edges;
            d["last_lsn"] = es.last_lsn;
            d["dim"] = es.dim;
            d["avx2_enabled"] = es.avx2_enabled;
            return d;
        });
}
