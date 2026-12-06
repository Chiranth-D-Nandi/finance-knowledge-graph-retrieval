#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bitvecdb/common.hpp"
#include "bitvecdb/vfs.hpp"

namespace bitvecdb {

struct SnapshotData {
    uint64_t checkpoint_lsn = 0;
    uint32_t dim = 0;
    std::vector<DocumentInput> docs;
    std::vector<EdgeRecord> edges;
};

class SnapshotManager {
public:
    static constexpr uint32_t SNAPSHOT_MAGIC = 0x4256534EUL; // 'BVSN'
    static constexpr uint32_t SNAPSHOT_VERSION = 1;

    SnapshotManager(std::shared_ptr<IVFS> vfs, std::string dir_path);

    // Atomic persistence pattern: write snapshot.tmp -> fsync(tmp) -> atomic rename -> fsync(dir)
    bool save(const SnapshotData& data);

    // Loads snapshot.bin if present and CRC32C-valid; returns false cleanly if absent or corrupt.
    bool load(SnapshotData& out) const;

    std::string snapshot_path() const { return dir_path_ + "/snapshot.bin"; }
    std::string temp_path() const { return dir_path_ + "/snapshot.tmp"; }

private:
    std::shared_ptr<IVFS> vfs_;
    std::string dir_path_;
};

}  // namespace bitvecdb
