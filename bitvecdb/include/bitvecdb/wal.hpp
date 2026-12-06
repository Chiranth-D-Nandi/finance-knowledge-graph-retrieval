#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "bitvecdb/common.hpp"
#include "bitvecdb/vfs.hpp"

namespace bitvecdb {

enum class WALRecordType : uint8_t {
    PUT_DOC = 1,
    DELETE_DOC = 2,
    PUT_EDGE = 3,
    DELETE_EDGE = 4,
    CHECKPOINT = 5,
};

struct WALRecord {
    uint64_t lsn = 0;
    WALRecordType type = WALRecordType::PUT_DOC;
    std::vector<uint8_t> payload;
};

// Binary framing:
// [4B magic 0x4256574C ('BVWL')][1B version=1][1B type][2B reserved]
// [8B LSN][4B payload_len][payload bytes][4B CRC32C over header(16B after magic) + payload]
// Using fixed 24-byte overhead per record with CRC32C checksums.
class WAL {
public:
    static constexpr uint32_t MAGIC = 0x4256574CUL;
    static constexpr uint8_t VERSION = 1;
    static constexpr size_t HEADER_SIZE = 20;   // magic(4) + ver(1) + type(1) + res(2) + lsn(8) + len(4)
    static constexpr size_t TRAILER_SIZE = 4;   // crc32c(4)

    WAL(std::shared_ptr<IVFS> vfs, std::string wal_path, SyncPolicy policy = SyncPolicy::FSYNC_EACH);

    uint64_t append(WALRecordType type, const std::vector<uint8_t>& payload);
    void sync();

    // Replay WAL records starting after `min_lsn`. Automatically detects & truncates torn/corrupt tail.
    struct ReplayStats {
        uint64_t records_replayed = 0;
        uint64_t last_valid_lsn = 0;
        bool truncated_torn_tail = false;
        uint64_t truncated_bytes = 0;
    };

    ReplayStats replay(
        uint64_t min_lsn,
        const std::function<void(const WALRecord&)>& callback
    );

    // Compact WAL after atomic snapshot succeeds.
    void reset_after_checkpoint(uint64_t checkpoint_lsn);

    uint64_t current_lsn() const { return next_lsn_ - 1; }
    void set_next_lsn(uint64_t lsn) { next_lsn_ = lsn; }

    static uint32_t crc32c(const uint8_t* data, size_t len);

    // Binary encoding helpers for DocumentInput / EdgeRecord / external IDs
    static std::vector<uint8_t> encode_put_doc(const DocumentInput& doc);
    static bool decode_put_doc(const std::vector<uint8_t>& bytes, DocumentInput& out);

    static std::vector<uint8_t> encode_delete_doc(const std::string& ext_id);
    static bool decode_delete_doc(const std::vector<uint8_t>& bytes, std::string& out_ext_id);

    static std::vector<uint8_t> encode_put_edge(const EdgeRecord& edge);
    static bool decode_put_edge(const std::vector<uint8_t>& bytes, EdgeRecord& out);

private:
    std::shared_ptr<IVFS> vfs_;
    std::string wal_path_;
    SyncPolicy policy_;
    uint64_t next_lsn_ = 1;
    uint32_t group_pending_ = 0;
};

}  // namespace bitvecdb
