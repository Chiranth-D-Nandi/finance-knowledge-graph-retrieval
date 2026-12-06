#include "bitvecdb/wal.hpp"

#include <cstring>

namespace bitvecdb {

namespace {

inline void write_u8(std::vector<uint8_t>& buf, uint8_t v) {
    buf.push_back(v);
}

inline void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}

inline void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}

inline void write_i64(std::vector<uint8_t>& buf, int64_t v) {
    write_u64(buf, static_cast<uint64_t>(v));
}

inline void write_f32(std::vector<uint8_t>& buf, float v) {
    uint32_t raw = 0;
    std::memcpy(&raw, &v, sizeof(float));
    write_u32(buf, raw);
}

inline void write_f64(std::vector<uint8_t>& buf, double v) {
    uint64_t raw = 0;
    std::memcpy(&raw, &v, sizeof(double));
    write_u64(buf, raw);
}

inline void write_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_u32(buf, static_cast<uint32_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

inline bool read_u8(const uint8_t* p, size_t len, size_t& off, uint8_t& out) {
    if (off + 1 > len) return false;
    out = p[off++];
    return true;
}

inline bool read_u32(const uint8_t* p, size_t len, size_t& off, uint32_t& out) {
    if (off + 4 > len) return false;
    out = 0;
    for (int i = 0; i < 4; ++i) out |= static_cast<uint32_t>(p[off++]) << (i * 8);
    return true;
}

inline bool read_u64(const uint8_t* p, size_t len, size_t& off, uint64_t& out) {
    if (off + 8 > len) return false;
    out = 0;
    for (int i = 0; i < 8; ++i) out |= static_cast<uint64_t>(p[off++]) << (i * 8);
    return true;
}

inline bool read_i64(const uint8_t* p, size_t len, size_t& off, int64_t& out) {
    uint64_t raw = 0;
    if (!read_u64(p, len, off, raw)) return false;
    out = static_cast<int64_t>(raw);
    return true;
}

inline bool read_f32(const uint8_t* p, size_t len, size_t& off, float& out) {
    uint32_t raw = 0;
    if (!read_u32(p, len, off, raw)) return false;
    std::memcpy(&out, &raw, sizeof(float));
    return true;
}

inline bool read_f64(const uint8_t* p, size_t len, size_t& off, double& out) {
    uint64_t raw = 0;
    if (!read_u64(p, len, off, raw)) return false;
    std::memcpy(&out, &raw, sizeof(double));
    return true;
}

inline bool read_str(const uint8_t* p, size_t len, size_t& off, std::string& out) {
    uint32_t sz = 0;
    if (!read_u32(p, len, off, sz)) return false;
    if (off + sz > len) return false;
    out.assign(reinterpret_cast<const char*>(p + off), sz);
    off += sz;
    return true;
}

}  // namespace

uint32_t WAL::crc32c(const uint8_t* data, size_t len) {
    // Castagnoli CRC32C polynomial 0x82F63B78 (portable table-free or 256-entry LUT)
    static uint32_t table[256];
    static bool initialized = false;
    if (!initialized) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t crc = i;
            for (int j = 0; j < 8; ++j) {
                crc = (crc & 1) ? ((crc >> 1) ^ 0x82F63B78UL) : (crc >> 1);
            }
            table[i] = crc;
        }
        initialized = true;
    }
    uint32_t crc = 0xFFFFFFFFUL;
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ table[(crc ^ data[i]) & 0xFF];
    }
    return crc ^ 0xFFFFFFFFUL;
}

WAL::WAL(std::shared_ptr<IVFS> vfs, std::string wal_path, SyncPolicy policy)
    : vfs_(std::move(vfs)), wal_path_(std::move(wal_path)), policy_(policy) {}

uint64_t WAL::append(WALRecordType type, const std::vector<uint8_t>& payload) {
    uint64_t lsn = next_lsn_++;
    std::vector<uint8_t> frame;
    frame.reserve(HEADER_SIZE + payload.size() + TRAILER_SIZE);

    write_u32(frame, MAGIC);
    write_u8(frame, VERSION);
    write_u8(frame, static_cast<uint8_t>(type));
    write_u8(frame, 0);
    write_u8(frame, 0);
    write_u64(frame, lsn);
    write_u32(frame, static_cast<uint32_t>(payload.size()));
    frame.insert(frame.end(), payload.begin(), payload.end());

    // CRC covers bytes [4 .. HEADER_SIZE + payload.size())
    uint32_t crc = crc32c(frame.data() + 4, frame.size() - 4);
    write_u32(frame, crc);

    vfs_->append(wal_path_, frame.data(), frame.size());

    if (policy_ == SyncPolicy::FSYNC_EACH) {
        vfs_->fsync_file(wal_path_);
    } else if (policy_ == SyncPolicy::GROUP_COMMIT) {
        if (++group_pending_ >= 16) {
            vfs_->fsync_file(wal_path_);
            group_pending_ = 0;
        }
    }
    return lsn;
}

void WAL::sync() {
    if (vfs_->exists(wal_path_)) {
        vfs_->fsync_file(wal_path_);
    }
    group_pending_ = 0;
}

WAL::ReplayStats WAL::replay(
    uint64_t min_lsn,
    const std::function<void(const WALRecord&)>& callback
) {
    ReplayStats st;
    st.last_valid_lsn = min_lsn;
    if (!vfs_->exists(wal_path_)) {
        return st;
    }

    std::vector<uint8_t> buf;
    if (!vfs_->read_all(wal_path_, buf) || buf.empty()) {
        return st;
    }

    size_t offset = 0;
    size_t valid_end = 0;
    const size_t total = buf.size();

    while (offset < total) {
        if (offset + HEADER_SIZE + TRAILER_SIZE > total) {
            st.truncated_torn_tail = true;
            break;
        }
        size_t cur = offset;
        uint32_t magic = 0;
        uint8_t ver = 0, rtype = 0, res1 = 0, res2 = 0;
        uint64_t lsn = 0;
        uint32_t plen = 0;

        if (!read_u32(buf.data(), total, cur, magic) || magic != MAGIC) {
            st.truncated_torn_tail = true;
            break;
        }
        if (!read_u8(buf.data(), total, cur, ver) || ver != VERSION) {
            st.truncated_torn_tail = true;
            break;
        }
        read_u8(buf.data(), total, cur, rtype);
        read_u8(buf.data(), total, cur, res1);
        read_u8(buf.data(), total, cur, res2);
        read_u64(buf.data(), total, cur, lsn);
        read_u32(buf.data(), total, cur, plen);

        if (cur + plen + TRAILER_SIZE > total) {
            st.truncated_torn_tail = true;
            break;
        }
        size_t crc_start = offset + 4;
        size_t crc_len = (HEADER_SIZE - 4) + plen;
        uint32_t expected_crc = crc32c(buf.data() + crc_start, crc_len);

        size_t crc_off = cur + plen;
        uint32_t actual_crc = 0;
        read_u32(buf.data(), total, crc_off, actual_crc);
        if (actual_crc != expected_crc) {
            st.truncated_torn_tail = true;
            break;
        }

        WALRecord rec;
        rec.lsn = lsn;
        rec.type = static_cast<WALRecordType>(rtype);
        rec.payload.assign(buf.begin() + static_cast<std::ptrdiff_t>(cur),
                           buf.begin() + static_cast<std::ptrdiff_t>(cur + plen));

        if (lsn > min_lsn) {
            callback(rec);
            ++st.records_replayed;
        }
        if (lsn > st.last_valid_lsn) {
            st.last_valid_lsn = lsn;
        }
        offset = crc_off;
        valid_end = offset;
    }

    if (st.truncated_torn_tail) {
        st.truncated_bytes = total - valid_end;
        vfs_->truncate_file(wal_path_, valid_end);
        vfs_->fsync_file(wal_path_);
    }

    if (st.last_valid_lsn >= next_lsn_) {
        next_lsn_ = st.last_valid_lsn + 1;
    }
    return st;
}

void WAL::reset_after_checkpoint(uint64_t checkpoint_lsn) {
    vfs_->write_all(wal_path_, nullptr, 0);
    vfs_->fsync_file(wal_path_);
    if (checkpoint_lsn >= next_lsn_) {
        next_lsn_ = checkpoint_lsn + 1;
    }
}

std::vector<uint8_t> WAL::encode_put_doc(const DocumentInput& doc) {
    std::vector<uint8_t> out;
    write_str(out, doc.ext_id);
    write_u32(out, static_cast<uint32_t>(doc.vector.size()));
    for (float v : doc.vector) write_f32(out, v);
    write_str(out, doc.text);

    write_u32(out, static_cast<uint32_t>(doc.metadata.int_fields.size()));
    for (const auto& kv : doc.metadata.int_fields) {
        write_str(out, kv.first);
        write_i64(out, kv.second);
    }
    write_u32(out, static_cast<uint32_t>(doc.metadata.str_fields.size()));
    for (const auto& kv : doc.metadata.str_fields) {
        write_str(out, kv.first);
        write_str(out, kv.second);
    }
    write_u32(out, static_cast<uint32_t>(doc.metadata.set_fields.size()));
    for (const auto& kv : doc.metadata.set_fields) {
        write_str(out, kv.first);
        write_u32(out, static_cast<uint32_t>(kv.second.size()));
        for (const auto& item : kv.second) write_str(out, item);
    }
    return out;
}

bool WAL::decode_put_doc(const std::vector<uint8_t>& bytes, DocumentInput& out) {
    size_t off = 0;
    const size_t n = bytes.size();
    const uint8_t* p = bytes.data();
    if (!read_str(p, n, off, out.ext_id)) return false;

    uint32_t vlen = 0;
    if (!read_u32(p, n, off, vlen)) return false;
    out.vector.resize(vlen);
    for (uint32_t i = 0; i < vlen; ++i) {
        if (!read_f32(p, n, off, out.vector[i])) return false;
    }
    if (!read_str(p, n, off, out.text)) return false;

    uint32_t ni = 0;
    if (!read_u32(p, n, off, ni)) return false;
    out.metadata.int_fields.clear();
    for (uint32_t i = 0; i < ni; ++i) {
        std::string k;
        int64_t v = 0;
        if (!read_str(p, n, off, k) || !read_i64(p, n, off, v)) return false;
        out.metadata.int_fields[std::move(k)] = v;
    }

    uint32_t ns = 0;
    if (!read_u32(p, n, off, ns)) return false;
    out.metadata.str_fields.clear();
    for (uint32_t i = 0; i < ns; ++i) {
        std::string k, v;
        if (!read_str(p, n, off, k) || !read_str(p, n, off, v)) return false;
        out.metadata.str_fields[std::move(k)] = std::move(v);
    }

    uint32_t nset = 0;
    if (!read_u32(p, n, off, nset)) return false;
    out.metadata.set_fields.clear();
    for (uint32_t i = 0; i < nset; ++i) {
        std::string k;
        uint32_t m = 0;
        if (!read_str(p, n, off, k) || !read_u32(p, n, off, m)) return false;
        std::vector<std::string> vals;
        vals.reserve(m);
        for (uint32_t j = 0; j < m; ++j) {
            std::string item;
            if (!read_str(p, n, off, item)) return false;
            vals.push_back(std::move(item));
        }
        out.metadata.set_fields[std::move(k)] = std::move(vals);
    }
    return true;
}

std::vector<uint8_t> WAL::encode_delete_doc(const std::string& ext_id) {
    std::vector<uint8_t> out;
    write_str(out, ext_id);
    return out;
}

bool WAL::decode_delete_doc(const std::vector<uint8_t>& bytes, std::string& out_ext_id) {
    size_t off = 0;
    return read_str(bytes.data(), bytes.size(), off, out_ext_id);
}

std::vector<uint8_t> WAL::encode_put_edge(const EdgeRecord& edge) {
    std::vector<uint8_t> out;
    write_str(out, edge.src_id);
    write_str(out, edge.dst_id);
    write_str(out, edge.edge_type);
    write_f64(out, edge.weight);
    write_i64(out, edge.valid_from);
    write_i64(out, edge.valid_to);
    write_u8(out, edge.has_valid_to ? 1 : 0);
    write_i64(out, edge.recorded_at);
    return out;
}

bool WAL::decode_put_edge(const std::vector<uint8_t>& bytes, EdgeRecord& out) {
    size_t off = 0;
    const size_t n = bytes.size();
    const uint8_t* p = bytes.data();
    if (!read_str(p, n, off, out.src_id)) return false;
    if (!read_str(p, n, off, out.dst_id)) return false;
    if (!read_str(p, n, off, out.edge_type)) return false;
    if (!read_f64(p, n, off, out.weight)) return false;
    if (!read_i64(p, n, off, out.valid_from)) return false;
    if (!read_i64(p, n, off, out.valid_to)) return false;
    uint8_t flag = 0;
    if (!read_u8(p, n, off, flag)) return false;
    out.has_valid_to = (flag != 0);
    if (!read_i64(p, n, off, out.recorded_at)) return false;
    return true;
}

}  // namespace bitvecdb
