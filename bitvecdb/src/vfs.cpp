#include "bitvecdb/vfs.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>

#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace bitvecdb {

bool PosixVFS::mkdir_p(const std::string& path) {
    if (path.empty()) return true;
    std::error_code ec;
    fs::create_directories(fs::path(path), ec);
    return !ec;
}

bool PosixVFS::exists(const std::string& path) const {
    std::error_code ec;
    return fs::exists(fs::path(path), ec);
}

uint64_t PosixVFS::file_size(const std::string& path) const {
    std::error_code ec;
    auto sz = fs::file_size(fs::path(path), ec);
    return ec ? 0 : static_cast<uint64_t>(sz);
}

bool PosixVFS::append(const std::string& path, const uint8_t* data, size_t len) {
    ++io_ops_;
    std::ofstream out(fs::path(path), std::ios::binary | std::ios::app);
    if (!out.is_open()) return false;
    if (len > 0) {
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    }
    out.flush();
    return out.good();
}

bool PosixVFS::write_all(const std::string& path, const uint8_t* data, size_t len) {
    ++io_ops_;
    std::ofstream out(fs::path(path), std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    if (len > 0) {
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    }
    out.flush();
    return out.good();
}

bool PosixVFS::read_all(const std::string& path, std::vector<uint8_t>& out_buf) const {
    std::ifstream in(fs::path(path), std::ios::binary | std::ios::ate);
    if (!in.is_open()) return false;
    auto sz = in.tellg();
    if (sz < 0) return false;
    out_buf.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (sz > 0) {
        in.read(reinterpret_cast<char*>(out_buf.data()), sz);
    }
    return in.good() || in.eof();
}

bool PosixVFS::truncate_file(const std::string& path, uint64_t new_size) {
    ++io_ops_;
    std::error_code ec;
    fs::resize_file(fs::path(path), new_size, ec);
    return !ec;
}

bool PosixVFS::fsync_file(const std::string& path) {
    ++io_ops_;
#ifdef _WIN32
    int fd = _open(path.c_str(), _O_RDWR | _O_BINARY);
    if (fd < 0) {
        fd = _open(path.c_str(), _O_RDONLY | _O_BINARY);
    }
    if (fd < 0) return false;
    int rc = _commit(fd);
    _close(fd);
    return rc == 0;
#else
    int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
#endif
}

bool PosixVFS::fsync_dir(const std::string& dir_path) {
    ++io_ops_;
#ifdef _WIN32
    // Windows NTFS directory metadata commits synchronously on MoveFileEx MOVEFILE_WRITE_THROUGH
    (void)dir_path;
    return true;
#else
    int fd = ::open(dir_path.empty() ? "." : dir_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
#endif
}

bool PosixVFS::atomic_rename(const std::string& src_path, const std::string& dst_path) {
    ++io_ops_;
#ifdef _WIN32
    return MoveFileExA(
               src_path.c_str(),
               dst_path.c_str(),
               MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH
           ) != 0;
#else
    std::error_code ec;
    fs::rename(fs::path(src_path), fs::path(dst_path), ec);
    return !ec;
#endif
}

bool PosixVFS::remove_file(const std::string& path) {
    ++io_ops_;
    std::error_code ec;
    return fs::remove(fs::path(path), ec);
}

// ============================================================================
// FaultInjectingVFS (Deterministic ALICE / Ferrite Crash Simulator)
// ============================================================================

void FaultInjectingVFS::apply_op(
    std::unordered_map<std::string, std::vector<uint8_t>>& target,
    const PendingOp& op
) {
    if (op.kind == PendingOp::APPEND) {
        auto& buf = target[op.path];
        buf.insert(buf.end(), op.bytes.begin(), op.bytes.end());
    } else if (op.kind == PendingOp::WRITE_ALL) {
        target[op.path] = op.bytes;
    } else if (op.kind == PendingOp::TRUNCATE) {
        auto it = target.find(op.path);
        if (it != target.end() && op.truncate_size < it->second.size()) {
            it->second.resize(static_cast<size_t>(op.truncate_size));
        }
    }
}

bool FaultInjectingVFS::mkdir_p(const std::string& path) {
    (void)path;
    return true;
}

bool FaultInjectingVFS::exists(const std::string& path) const {
    return cache_files_.find(path) != cache_files_.end();
}

uint64_t FaultInjectingVFS::file_size(const std::string& path) const {
    auto it = cache_files_.find(path);
    return it == cache_files_.end() ? 0 : static_cast<uint64_t>(it->second.size());
}

bool FaultInjectingVFS::append(const std::string& path, const uint8_t* data, size_t len) {
    ++io_ops_;
    PendingOp op{PendingOp::APPEND, path, std::vector<uint8_t>(data, data + len), 0};
    apply_op(cache_files_, op);
    pending_ops_.push_back(std::move(op));
    return true;
}

bool FaultInjectingVFS::write_all(const std::string& path, const uint8_t* data, size_t len) {
    ++io_ops_;
    PendingOp op{PendingOp::WRITE_ALL, path, std::vector<uint8_t>(data, data + len), 0};
    apply_op(cache_files_, op);
    pending_ops_.push_back(std::move(op));
    return true;
}

bool FaultInjectingVFS::read_all(const std::string& path, std::vector<uint8_t>& out) const {
    auto it = cache_files_.find(path);
    if (it == cache_files_.end()) return false;
    out = it->second;
    return true;
}

bool FaultInjectingVFS::truncate_file(const std::string& path, uint64_t new_size) {
    ++io_ops_;
    PendingOp op{PendingOp::TRUNCATE, path, {}, new_size};
    apply_op(cache_files_, op);
    pending_ops_.push_back(std::move(op));
    return true;
}

bool FaultInjectingVFS::fsync_file(const std::string& path) {
    ++io_ops_;
    // Flush all pending ops targeting `path` to durable_files_
    std::vector<PendingOp> remaining;
    remaining.reserve(pending_ops_.size());
    for (const auto& op : pending_ops_) {
        if (op.path == path) {
            apply_op(durable_files_, op);
        } else {
            remaining.push_back(op);
        }
    }
    pending_ops_ = std::move(remaining);
    auto it = cache_files_.find(path);
    if (it != cache_files_.end()) {
        durable_files_[path] = it->second;
    }
    return true;
}

bool FaultInjectingVFS::fsync_dir(const std::string& dir_path) {
    ++io_ops_;
    (void)dir_path;
    return true;
}

bool FaultInjectingVFS::atomic_rename(const std::string& src_path, const std::string& dst_path) {
    ++io_ops_;
    auto it_c = cache_files_.find(src_path);
    if (it_c == cache_files_.end()) return false;
    cache_files_[dst_path] = it_c->second;
    cache_files_.erase(src_path);

    // On POSIX/NTFS atomic rename moves the fsync'd file cleanly onto dst_path
    auto it_d = durable_files_.find(src_path);
    if (it_d != durable_files_.end()) {
        durable_files_[dst_path] = it_d->second;
        durable_files_.erase(src_path);
    }
    pending_ops_.erase(
        std::remove_if(pending_ops_.begin(), pending_ops_.end(), [&](const PendingOp& op) {
            return op.path == src_path;
        }),
        pending_ops_.end()
    );
    return true;
}

bool FaultInjectingVFS::remove_file(const std::string& path) {
    ++io_ops_;
    cache_files_.erase(path);
    durable_files_.erase(path);
    pending_ops_.erase(
        std::remove_if(pending_ops_.begin(), pending_ops_.end(), [&](const PendingOp& op) {
            return op.path == path;
        }),
        pending_ops_.end()
    );
    return true;
}

void FaultInjectingVFS::simulate_power_loss(uint64_t seed, bool allow_torn_tail) {
    std::mt19937_64 rng(seed);
    std::unordered_map<std::string, std::vector<uint8_t>> post_crash = durable_files_;

    if (!pending_ops_.empty()) {
        // Choose a random prefix of unflushed ops (possibly reordered across files) to reach disk before power cut
        std::vector<size_t> order(pending_ops_.size());
        std::iota(order.begin(), order.end(), 0);
        if (order.size() > 1 && (rng() % 2 == 0)) {
            // Reorder across different paths (realistic OS page-cache writeback reordering)
            std::shuffle(order.begin(), order.end(), rng);
        }
        size_t keep = static_cast<size_t>(rng() % (order.size() + 1));
        for (size_t i = 0; i < keep; ++i) {
            PendingOp op = pending_ops_[order[i]];
            if (allow_torn_tail && i + 1 == keep && op.kind == PendingOp::APPEND && op.bytes.size() > 4) {
                // Inject a torn partial write (cuts mid-record)
                size_t cut = 1 + static_cast<size_t>(rng() % (op.bytes.size() - 1));
                op.bytes.resize(cut);
            }
            apply_op(post_crash, op);
        }
    }

    durable_files_ = post_crash;
    cache_files_ = std::move(post_crash);
    pending_ops_.clear();
}

}  // namespace bitvecdb
