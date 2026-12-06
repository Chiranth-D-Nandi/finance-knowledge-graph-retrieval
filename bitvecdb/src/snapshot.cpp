#include "bitvecdb/snapshot.hpp"
#include "bitvecdb/wal.hpp"

#include <cstring>

namespace bitvecdb {

namespace {

inline void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}

inline void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}

inline void append_blob(std::vector<uint8_t>& buf, const std::vector<uint8_t>& b) {
    append_u32(buf, static_cast<uint32_t>(b.size()));
    buf.insert(buf.end(), b.begin(), b.end());
}

inline bool pull_u32(const uint8_t* p, size_t n, size_t& off, uint32_t& v) {
    if (off + 4 > n) return false;
    v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[off++]) << (i * 8);
    return true;
}

inline bool pull_u64(const uint8_t* p, size_t n, size_t& off, uint64_t& v) {
    if (off + 8 > n) return false;
    v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[off++]) << (i * 8);
    return true;
}

inline bool pull_blob(const uint8_t* p, size_t n, size_t& off, std::vector<uint8_t>& out) {
    uint32_t sz = 0;
    if (!pull_u32(p, n, off, sz) || off + sz > n) return false;
    out.assign(p + off, p + off + sz);
    off += sz;
    return true;
}

}  // namespace

SnapshotManager::SnapshotManager(std::shared_ptr<IVFS> vfs, std::string dir_path)
    : vfs_(std::move(vfs)), dir_path_(std::move(dir_path)) {}

bool SnapshotManager::save(const SnapshotData& data) {
    if (!vfs_->mkdir_p(dir_path_)) return false;

    std::vector<uint8_t> buf;
    append_u32(buf, SNAPSHOT_MAGIC);
    append_u32(buf, SNAPSHOT_VERSION);
    append_u64(buf, data.checkpoint_lsn);
    append_u32(buf, data.dim);
    append_u32(buf, static_cast<uint32_t>(data.docs.size()));
    for (const auto& d : data.docs) {
        append_blob(buf, WAL::encode_put_doc(d));
    }
    append_u32(buf, static_cast<uint32_t>(data.edges.size()));
    for (const auto& e : data.edges) {
        append_blob(buf, WAL::encode_put_edge(e));
    }
    uint32_t crc = WAL::crc32c(buf.data(), buf.size());
    append_u32(buf, crc);

    std::string tmp = temp_path();
    std::string dst = snapshot_path();
    if (!vfs_->write_all(tmp, buf.data(), buf.size())) return false;
    if (!vfs_->fsync_file(tmp)) return false;
    if (!vfs_->atomic_rename(tmp, dst)) return false;
    return vfs_->fsync_dir(dir_path_);
}

bool SnapshotManager::load(SnapshotData& out) const {
    std::string dst = snapshot_path();
    if (!vfs_->exists(dst)) return false;

    std::vector<uint8_t> buf;
    if (!vfs_->read_all(dst, buf) || buf.size() < 28) return false;

    size_t body_len = buf.size() - 4;
    uint32_t expected_crc = WAL::crc32c(buf.data(), body_len);
    size_t tail_off = body_len;
    uint32_t actual_crc = 0;
    pull_u32(buf.data(), buf.size(), tail_off, actual_crc);
    if (actual_crc != expected_crc) return false;

    size_t off = 0;
    uint32_t magic = 0, ver = 0, n_docs = 0, n_edges = 0;
    if (!pull_u32(buf.data(), body_len, off, magic) || magic != SNAPSHOT_MAGIC) return false;
    if (!pull_u32(buf.data(), body_len, off, ver) || ver != SNAPSHOT_VERSION) return false;
    if (!pull_u64(buf.data(), body_len, off, out.checkpoint_lsn)) return false;
    if (!pull_u32(buf.data(), body_len, off, out.dim)) return false;
    if (!pull_u32(buf.data(), body_len, off, n_docs)) return false;

    out.docs.clear();
    out.docs.reserve(n_docs);
    for (uint32_t i = 0; i < n_docs; ++i) {
        std::vector<uint8_t> blob;
        if (!pull_blob(buf.data(), body_len, off, blob)) return false;
        DocumentInput doc;
        if (!WAL::decode_put_doc(blob, doc)) return false;
        out.docs.push_back(std::move(doc));
    }

    if (!pull_u32(buf.data(), body_len, off, n_edges)) return false;
    out.edges.clear();
    out.edges.reserve(n_edges);
    for (uint32_t i = 0; i < n_edges; ++i) {
        std::vector<uint8_t> blob;
        if (!pull_blob(buf.data(), body_len, off, blob)) return false;
        EdgeRecord edge;
        if (!WAL::decode_put_edge(blob, edge)) return false;
        out.edges.push_back(std::move(edge));
    }
    return true;
}

}  // namespace bitvecdb
