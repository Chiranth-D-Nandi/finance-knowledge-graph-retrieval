#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <random>
#include <set>
#include <thread>
#include <vector>

#include "bitvecdb/bitvec_engine.hpp"
#include "bitvecdb/simd_kernels.hpp"

using namespace bitvecdb;
namespace fs = std::filesystem;

static void test_simd_parity() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<size_t> dims = {1, 7, 15, 31, 128, 384, 768, 1536};
    for (size_t d : dims) {
        std::vector<float> a(d), b(d);
        for (size_t i = 0; i < d; ++i) {
            a[i] = dist(rng);
            b[i] = dist(rng);
        }
        float ref_dot = dot_product_scalar(a.data(), b.data(), d);
        float simd_dot = dot_product_simd(a.data(), b.data(), d);
        assert(std::fabs(ref_dot - simd_dot) < 1e-3f);

        float ref_l2 = l2_squared_scalar(a.data(), b.data(), d);
        float simd_l2 = l2_squared_simd(a.data(), b.data(), d);
        assert(std::fabs(ref_l2 - simd_l2) < 1e-2f);
    }
    std::cout << "[PASS] AVX2/scalar parity across dims 1..1536 (avx2=" << avx2_supported_at_compile_time() << ")\n";
}

static void test_acorn_vs_naive_recall() {
    // Clustered synthetic dataset (6,000 docs, dim=64, 20 buckets -> 5% selectivity per tag)
    const uint32_t N = 6000;
    const uint32_t D = 64;
    std::mt19937 rng(777);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    EngineConfig cfg;
    cfg.dim = D;
    cfg.sync_policy = SyncPolicy::NONE;
    cfg.hnsw.M = 16;
    cfg.hnsw.ef_construction = 128;
    cfg.hnsw.ef_search = 64;
    cfg.hnsw.exact_scan_threshold = 100; // force graph path at 5% (300 docs) for ACORN vs naive test

    auto vfs = std::make_shared<FaultInjectingVFS>();
    BitVecEngine eng(cfg, vfs);

    std::vector<DocumentInput> batch;
    batch.reserve(N);
    for (uint32_t i = 0; i < N; ++i) {
        DocumentInput doc;
        doc.ext_id = "d_" + std::to_string(i);
        doc.vector.resize(D);
        for (uint32_t k = 0; k < D; ++k) doc.vector[k] = norm(rng);
        doc.text = "document payload " + std::to_string(i);
        doc.metadata.str_fields["bucket"] = "b_" + std::to_string(i % 20); // 5% selectivity
        doc.metadata.int_fields["ts"] = static_cast<int64_t>(1000 + (i % 100));
        batch.push_back(std::move(doc));
    }
    eng.upsert_batch(batch);

    MetadataFilter flt;
    flt.str_preds.push_back(StrPredicate{"bucket", FilterOp::EQ, {"b_3"}});
    flt.int_preds.push_back(IntPredicate{"ts", FilterOp::LE, 1080, 0});

    double sum_acorn_recall = 0.0;
    double sum_naive_recall = 0.0;
    const int Q = 25;
    for (int qi = 0; qi < Q; ++qi) {
        std::vector<float> q(D);
        for (uint32_t k = 0; k < D; ++k) q[k] = norm(rng);

        SearchStats st_exact, st_acorn, st_naive;
        auto exact = eng.search_dense(q, flt, 10, st_exact, HNSWAcornIndex::ForcedMode::FORCE_EXACT_SIMD);
        auto acorn = eng.search_dense(q, flt, 10, st_acorn, HNSWAcornIndex::ForcedMode::FORCE_ACORN_1);
        auto naive = eng.search_dense(q, flt, 10, st_naive, HNSWAcornIndex::ForcedMode::FORCE_NAIVE_POSTFILTER);

        std::set<std::string> gt;
        for (const auto& r : exact) gt.insert(r.ext_id);

        int hit_acorn = 0, hit_naive = 0;
        for (const auto& r : acorn) if (gt.count(r.ext_id)) ++hit_acorn;
        for (const auto& r : naive) if (gt.count(r.ext_id)) ++hit_naive;

        sum_acorn_recall += static_cast<double>(hit_acorn) / 10.0;
        sum_naive_recall += static_cast<double>(hit_naive) / 10.0;
    }

    double acorn_r10 = sum_acorn_recall / Q;
    double naive_r10 = sum_naive_recall / Q;
    std::cout << "[INFO] 4%-selectivity Recall@10: ACORN-1=" << acorn_r10 << " vs NaivePostFilter=" << naive_r10 << "\n";
    assert(acorn_r10 >= 0.95);
    assert(acorn_r10 >= naive_r10);
    std::cout << "[PASS] ACORN-1 Recall@10 >= 0.95 verified\n";
}

static void test_bm25_delete_and_bitemporal_graph() {
    EngineConfig cfg;
    cfg.dim = 8;
    cfg.sync_policy = SyncPolicy::NONE;
    auto vfs = std::make_shared<FaultInjectingVFS>();
    BitVecEngine eng(cfg, vfs);

    DocumentInput d1{"c1", {1,0,0,0,0,0,0,0}, "credit risk allowance losses bank", {}};
    d1.metadata.str_fields["group"] = "A";
    d1.metadata.int_fields["ts"] = 100;

    DocumentInput d2{"c2", {0,1,0,0,0,0,0,0}, "semiconductor gpu accelerator demand", {}};
    d2.metadata.str_fields["group"] = "B";
    d2.metadata.int_fields["ts"] = 200;

    eng.upsert_batch({d1, d2});

    MetadataFilter f;
    f.int_preds.push_back(IntPredicate{"ts", FilterOp::LE, 150, 0});
    auto bm = eng.search_bm25("semiconductor credit risk", f, 5);
    assert(bm.size() == 1 && bm[0].ext_id == "c1");

    // Delete tombstone visibility
    eng.delete_document("c1");
    auto bm_after = eng.search_bm25("credit risk", MetadataFilter{}, 5);
    assert(bm_after.empty());

    // Bi-temporal graph + cycle guard
    eng.upsert_edge(EdgeRecord{"nodeA", "hub1", "links", 1.0, 100, 0, false, 100});
    eng.upsert_edge(EdgeRecord{"hub1", "nodeB", "links", 1.0, 100, 0, false, 100});
    eng.upsert_edge(EdgeRecord{"nodeB", "nodeA", "links", 1.0, 100, 0, false, 100}); // cycle
    eng.upsert_edge(EdgeRecord{"nodeA", "futureC", "links", 1.0, 300, 0, false, 300});

    auto res_200 = eng.traverse_graph("nodeA", 200, 3, 10);
    std::set<std::string> visited_ids;
    for (const auto& g : res_200) visited_ids.insert(g.node_id);
    assert(visited_ids.count("hub1") == 1);
    assert(visited_ids.count("nodeB") == 1);
    assert(visited_ids.count("futureC") == 0);
    assert(visited_ids.count("nodeA") == 0);
    std::cout << "[PASS] BM25 filtering, delete tombstones, and bi-temporal PIT graph\n";
}

static void test_mvcc_concurrent_rw() {
    EngineConfig cfg;
    cfg.dim = 32;
    cfg.sync_policy = SyncPolicy::NONE;
    auto vfs = std::make_shared<FaultInjectingVFS>();
    BitVecEngine eng(cfg, vfs);

    std::vector<DocumentInput> init;
    for (int i = 0; i < 200; ++i) {
        init.push_back(DocumentInput{
            "init_" + std::to_string(i),
            std::vector<float>(32, 0.1f + 0.001f * i),
            "concurrent item " + std::to_string(i),
            {}
        });
    }
    eng.upsert_batch(init);

    std::atomic<bool> stop{false};
    std::thread writer([&]() {
        for (int i = 0; i < 80; ++i) {
            eng.upsert_document(DocumentInput{
                "w_" + std::to_string(i),
                std::vector<float>(32, 0.5f),
                "written doc " + std::to_string(i),
                {}
            });
        }
        stop.store(true);
    });

    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&]() {
            std::vector<float> q(32, 0.25f);
            while (!stop.load()) {
                SearchStats st;
                auto res = eng.search_hybrid(q, "concurrent item", MetadataFilter{}, 5, 60, st);
                assert(!res.empty());
            }
        });
    }
    writer.join();
    for (auto& th : readers) th.join();
    assert(eng.stats().active_docs == 280);
    std::cout << "[PASS] MVCC concurrent readers + writer stress (active=" << eng.stats().active_docs << ")\n";
}

int main() {
    test_simd_parity();
    test_acorn_vs_naive_recall();
    test_bm25_delete_and_bitemporal_graph();
    test_mvcc_concurrent_rw();
    std::cout << "ALL C++ UNIT TESTS PASSED!\n";
    return 0;
}
