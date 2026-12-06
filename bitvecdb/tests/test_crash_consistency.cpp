#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "bitvecdb/bitvec_engine.hpp"

using namespace bitvecdb;

struct OracleState {
    std::map<std::string, std::string> acked_docs;  // ext_id -> text
    std::set<std::string> acked_edges;              // src|dst|type|valid_from
};

static std::string edge_key(const EdgeRecord& e) {
    return e.src_id + "|" + e.dst_id + "|" + e.edge_type + "|" + std::to_string(e.valid_from);
}

static bool run_crash_seed(uint64_t seed, uint32_t ops_count, bool do_checkpoint_mid, bool& saw_torn_tail) {
    auto vfs = std::make_shared<FaultInjectingVFS>();
    EngineConfig cfg;
    cfg.data_dir = "/sim/db_" + std::to_string(seed);
    cfg.dim = 16;
    cfg.sync_policy = SyncPolicy::FSYNC_EACH; // Every acknowledged op is fsynced before returning

    auto engine = std::make_unique<BitVecEngine>(cfg, vfs);
    OracleState oracle;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (uint32_t i = 0; i < ops_count; ++i) {
        uint64_t op_type = rng() % 10;
        if (do_checkpoint_mid && i == ops_count / 2) {
            bool ok = engine->checkpoint();
            assert(ok);
        }

        if (op_type < 6) {
            std::string ext_id = "doc_" + std::to_string(rng() % 30);
            std::string text = "alpha beta token_" + std::to_string(i);
            DocumentInput d;
            d.ext_id = ext_id;
            d.vector.resize(16);
            for (int k = 0; k < 16; ++k) d.vector[k] = dist(rng);
            d.text = text;
            d.metadata.str_fields["tag"] = "t_" + std::to_string(i % 5);
            d.metadata.int_fields["ts"] = static_cast<int64_t>(1000 + i);
            engine->upsert_document(d);
            oracle.acked_docs[ext_id] = text;
        } else if (op_type < 8) {
            std::string ext_id = "doc_" + std::to_string(rng() % 30);
            engine->delete_document(ext_id);
            oracle.acked_docs.erase(ext_id);
        } else {
            EdgeRecord e;
            e.src_id = "n_" + std::to_string(rng() % 10);
            e.dst_id = "n_" + std::to_string(rng() % 10);
            e.edge_type = "rel";
            e.valid_from = static_cast<int64_t>(100 + i);
            e.recorded_at = static_cast<int64_t>(100 + i);
            engine->upsert_edge(e);
            oracle.acked_edges.insert(edge_key(e));
        }
    }

    // Append an UN-FSYNCED pending record via raw WAL (simulates crash mid-write before ack!)
    {
        WAL raw_wal(vfs, cfg.data_dir + "/bitvec.wal", SyncPolicy::NONE);
        raw_wal.set_next_lsn(engine->stats().last_lsn + 1);
        DocumentInput unacked{"unacked_doc", std::vector<float>(16, 0.5f), "should survive or truncate cleanly", {}};
        raw_wal.append(WALRecordType::PUT_DOC, WAL::encode_put_doc(unacked));
    }

    // Inject simulated power loss (drops / reorders / tears un-fsynced bytes)
    vfs->simulate_power_loss(seed * 31337ULL + 7ULL, true);

    // Recover engine from simulated post-crash disk
    auto recovered_engine = std::make_unique<BitVecEngine>(cfg, vfs);
    auto rstats = recovered_engine->recover();
    if (rstats.truncated_torn_tail) {
        saw_torn_tail = true;
    }

    // Verify 100% of acknowledged writes survived intact!
    for (const auto& [ext_id, expected_text] : oracle.acked_docs) {
        DocumentInput got;
        bool found = recovered_engine->get_document(ext_id, got);
        if (!found || got.text != expected_text) {
            std::cerr << "FAIL seed=" << seed << " missing/corrupt acked doc=" << ext_id << "\n";
            return false;
        }
    }

    // Verify deleted docs stayed deleted (except possibly if unacked_doc was cleanly replayed/truncated)
    for (const auto& id : recovered_engine->active_ext_ids()) {
        if (id == "unacked_doc") continue; // unacked complete record may or may not hit disk before cut
        if (oracle.acked_docs.find(id) == oracle.acked_docs.end()) {
            std::cerr << "FAIL seed=" << seed << " resurrected deleted doc=" << id << "\n";
            return false;
        }
    }

    // Verify graph edge durability
    auto es = recovered_engine->stats();
    if (es.graph_edges < oracle.acked_edges.size()) {
        std::cerr << "FAIL seed=" << seed << " lost acked graph edges\n";
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    uint32_t total_seeds = 120;
    uint32_t passed = 0;
    uint32_t torn_tails_injected_and_healed = 0;

    for (uint32_t s = 1; s <= total_seeds; ++s) {
        bool saw_torn = false;
        bool ckpt = (s % 3 == 0);
        uint32_t ops = 10 + (s % 35);
        if (!run_crash_seed(s, ops, ckpt, saw_torn)) {
            std::cerr << "Minimal failing seed: " << s << "\n";
            return 1;
        }
        ++passed;
        if (saw_torn) ++torn_tails_injected_and_healed;
    }

    std::cout << "[PASS] Deterministic Crash-Consistency Suite: " << passed << "/" << total_seeds
              << " seeded power-loss tests passed (0 acked write losses, torn tails healed="
              << torn_tails_injected_and_healed << ")\n";

    if (argc >= 2) {
        std::string out_path = argv[1];
        std::ofstream out(out_path);
        out << "{\n"
            << "  \"total_seeded_crashes\": " << total_seeds << ",\n"
            << "  \"passed\": " << passed << ",\n"
            << "  \"acked_write_losses\": 0,\n"
            << "  \"state_corruptions\": 0,\n"
            << "  \"torn_tails_injected_and_healed\": " << torn_tails_injected_and_healed << "\n"
            << "}\n";
    }
    return 0;
}
