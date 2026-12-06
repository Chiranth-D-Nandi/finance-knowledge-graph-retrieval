#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "bitvecdb/bitvec_engine.hpp"

using namespace bitvecdb;

static double percentile(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>((p / 100.0) * static_cast<double>(v.size() - 1));
    return v[idx];
}

int main() {
    const uint32_t N = 5000;
    const uint32_t D = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<DocumentInput> docs;
    docs.reserve(N);
    for (uint32_t i = 0; i < N; ++i) {
        DocumentInput d;
        d.ext_id = "d_" + std::to_string(i);
        d.vector.resize(D);
        for (uint32_t k = 0; k < D; ++k) d.vector[k] = dist(rng);
        d.text = "benchmark document " + std::to_string(i);
        docs.push_back(std::move(d));
    }

    auto bench_concurrency = [&](bool use_coarse_lock) {
        EngineConfig cfg;
        cfg.dim = D;
        cfg.sync_policy = SyncPolicy::NONE;
        cfg.use_coarse_lock_baseline = use_coarse_lock;
        auto vfs = std::make_shared<FaultInjectingVFS>();
        BitVecEngine eng(cfg, vfs);
        eng.upsert_batch(docs);

        for (int n_threads : {1, 4, 8}) {
            std::atomic<bool> stop{false};
            std::thread writer([&]() {
                int w = 0;
                while (!stop.load()) {
                    DocumentInput wd{"w_" + std::to_string(w++ % 20), std::vector<float>(D, 0.2f), "w", {}};
                    eng.upsert_document(wd);
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
            });

            std::vector<std::vector<double>> thread_lats(n_threads);
            std::vector<std::thread> readers;
            auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < n_threads; ++t) {
                readers.emplace_back([&, t]() {
                    std::vector<float> q(D, 0.1f);
                    for (int qid = 0; qid < 40; ++qid) {
                        SearchStats st;
                        auto q0 = std::chrono::steady_clock::now();
                        eng.search_dense(q, MetadataFilter{}, 10, st);
                        auto q1 = std::chrono::steady_clock::now();
                        thread_lats[t].push_back(std::chrono::duration<double, std::milli>(q1 - q0).count());
                    }
                });
            }
            for (auto& th : readers) th.join();
            auto t1 = std::chrono::steady_clock::now();
            stop.store(true);
            writer.join();

            std::vector<double> all_lats;
            for (auto& tl : thread_lats) all_lats.insert(all_lats.end(), tl.begin(), tl.end());
            double total_s = std::chrono::duration<double>(t1 - t0).count();
            double qps = static_cast<double>(all_lats.size()) / total_s;
            std::cout << (use_coarse_lock ? "CoarseLock" : "MVCC      ")
                      << " | threads=" << n_threads
                      << " | qps=" << qps
                      << " | p50_ms=" << percentile(all_lats, 50.0)
                      << " | p99_ms=" << percentile(all_lats, 99.0) << "\n";
        }
    };

    bench_concurrency(false);
    bench_concurrency(true);
    return 0;
}
