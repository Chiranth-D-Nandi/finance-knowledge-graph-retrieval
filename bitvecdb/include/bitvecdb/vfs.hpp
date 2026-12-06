#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace bitvecdb {

// Abstract Virtual File System enabling deterministic ALICE-style crash injection.
class IVFS {
public:
    virtual ~IVFS() = default;

    virtual bool mkdir_p(const std::string& path) = 0;
    virtual bool exists(const std::string& path) const = 0;
    virtual uint64_t file_size(const std::string& path) const = 0;

    // Append raw bytes to file (creates if missing). Does NOT guarantee durability until fsync().
    virtual bool append(const std::string& path, const uint8_t* data, size_t len) = 0;

    // Atomically write full file contents (used for temporary snapshot files prior to rename).
    virtual bool write_all(const std::string& path, const uint8_t* data, size_t len) = 0;

    // Read full file bytes.
    virtual bool read_all(const std::string& path, std::vector<uint8_t>& out) const = 0;

    // Truncate file to exact byte length (used after torn WAL tail detection).
    virtual bool truncate_file(const std::string& path, uint64_t new_size) = 0;

    virtual bool fsync_file(const std::string& path) = 0;
    virtual bool fsync_dir(const std::string& dir_path) = 0;
    virtual bool atomic_rename(const std::string& src_path, const std::string& dst_path) = 0;
    virtual bool remove_file(const std::string& path) = 0;

    // Optional I/O event hook counter (number of logical write/fsync/rename ops observed).
    virtual uint64_t io_ops_count() const = 0;
};

class PosixVFS final : public IVFS {
public:
    bool mkdir_p(const std::string& path) override;
    bool exists(const std::string& path) const override;
    uint64_t file_size(const std::string& path) const override;
    bool append(const std::string& path, const uint8_t* data, size_t len) override;
    bool write_all(const std::string& path, const uint8_t* data, size_t len) override;
    bool read_all(const std::string& path, std::vector<uint8_t>& out) const override;
    bool truncate_file(const std::string& path, uint64_t new_size) override;
    bool fsync_file(const std::string& path) override;
    bool fsync_dir(const std::string& dir_path) override;
    bool atomic_rename(const std::string& src_path, const std::string& dst_path) override;
    bool remove_file(const std::string& path) override;
    uint64_t io_ops_count() const override { return io_ops_; }

private:
    uint64_t io_ops_ = 0;
};

// Deterministic Fault-Injecting Simulated Disk (ALICE / Ferrite model).
// Separates volatile OS page-cache / write buffers from durable disk state,
// modeling unflushed write drops, block reordering, and torn partial writes on crash.
class FaultInjectingVFS final : public IVFS {
public:
    struct PendingOp {
        enum Kind { APPEND, WRITE_ALL, TRUNCATE } kind;
        std::string path;
        std::vector<uint8_t> bytes;
        uint64_t truncate_size = 0;
    };

    bool mkdir_p(const std::string& path) override;
    bool exists(const std::string& path) const override;
    uint64_t file_size(const std::string& path) const override;
    bool append(const std::string& path, const uint8_t* data, size_t len) override;
    bool write_all(const std::string& path, const uint8_t* data, size_t len) override;
    bool read_all(const std::string& path, std::vector<uint8_t>& out) const override;
    bool truncate_file(const std::string& path, uint64_t new_size) override;
    bool fsync_file(const std::string& path) override;
    bool fsync_dir(const std::string& dir_path) override;
    bool atomic_rename(const std::string& src_path, const std::string& dst_path) override;
    bool remove_file(const std::string& path) override;
    uint64_t io_ops_count() const override { return io_ops_; }

    // Inject deterministic simulated power loss:
    // - Keeps all durable_files_ intact.
    // - For pending_ops_ not yet fsynced: randomly drops subset, optionally reorders
    //   independent ops across blocks, or persists a torn partial write prefix.
    void simulate_power_loss(uint64_t seed, bool allow_torn_tail = true);

    size_t pending_ops_count() const { return pending_ops_.size(); }

private:
    std::unordered_map<std::string, std::vector<uint8_t>> durable_files_;
    std::unordered_map<std::string, std::vector<uint8_t>> cache_files_;
    std::vector<PendingOp> pending_ops_;
    uint64_t io_ops_ = 0;

    static void apply_op(
        std::unordered_map<std::string, std::vector<uint8_t>>& target,
        const PendingOp& op
    );
};

}  // namespace bitvecdb
