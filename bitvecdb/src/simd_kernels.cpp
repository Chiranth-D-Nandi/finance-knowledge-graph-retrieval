#include "bitvecdb/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#include <malloc.h>
#endif

namespace bitvecdb {

namespace {

inline float* alloc_aligned_32(size_t num_floats) {
    size_t bytes = num_floats * sizeof(float);
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    return static_cast<float*>(_aligned_malloc(bytes, 32));
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 32, bytes) != 0) return nullptr;
    return static_cast<float*>(ptr);
#endif
}

inline void free_aligned_32(float* ptr) {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace

AlignedVectorArena::~AlignedVectorArena() {
    free_aligned_32(data_);
}

AlignedVectorArena::AlignedVectorArena(AlignedVectorArena&& other) noexcept
    : data_(other.data_), dim_(other.dim_), stride_floats_(other.stride_floats_),
      count_(other.count_), capacity_(other.capacity_) {
    other.data_ = nullptr;
    other.dim_ = 0;
    other.stride_floats_ = 0;
    other.count_ = 0;
    other.capacity_ = 0;
}

AlignedVectorArena& AlignedVectorArena::operator=(AlignedVectorArena&& other) noexcept {
    if (this != &other) {
        free_aligned_32(data_);
        data_ = other.data_;
        dim_ = other.dim_;
        stride_floats_ = other.stride_floats_;
        count_ = other.count_;
        capacity_ = other.capacity_;
        other.data_ = nullptr;
        other.dim_ = 0;
        other.stride_floats_ = 0;
        other.count_ = 0;
        other.capacity_ = 0;
    }
    return *this;
}

void AlignedVectorArena::configure(size_t dim) {
    clear();
    dim_ = dim;
    stride_floats_ = ((dim + 7) / 8) * 8; // Multiple of 8 floats = 32 bytes
    if (stride_floats_ == 0) stride_floats_ = 8;
}

void AlignedVectorArena::clear() {
    free_aligned_32(data_);
    data_ = nullptr;
    count_ = 0;
    capacity_ = 0;
}

AlignedVectorArena AlignedVectorArena::clone() const {
    AlignedVectorArena copy;
    if (dim_ == 0) return copy;
    copy.dim_ = dim_;
    copy.stride_floats_ = stride_floats_;
    if (capacity_ > 0 && data_) {
        copy.data_ = alloc_aligned_32(capacity_ * stride_floats_);
        std::memcpy(copy.data_, data_, capacity_ * stride_floats_ * sizeof(float));
        copy.capacity_ = capacity_;
        copy.count_ = count_;
    }
    return copy;
}

void AlignedVectorArena::grow_to(size_t new_cap) {
    if (new_cap <= capacity_) return;
    float* new_buf = alloc_aligned_32(new_cap * stride_floats_);
    std::memset(new_buf, 0, new_cap * stride_floats_ * sizeof(float));
    if (data_ && count_ > 0) {
        std::memcpy(new_buf, data_, count_ * stride_floats_ * sizeof(float));
    }
    free_aligned_32(data_);
    data_ = new_buf;
    capacity_ = new_cap;
}

uint32_t AlignedVectorArena::push_back(const float* vec, size_t dim) {
    if (stride_floats_ == 0) configure(dim);
    if (count_ == capacity_) {
        grow_to(capacity_ == 0 ? 64 : capacity_ * 2);
    }
    uint32_t slot = static_cast<uint32_t>(count_++);
    overwrite(slot, vec, dim);
    return slot;
}

void AlignedVectorArena::overwrite(uint32_t slot, const float* vec, size_t dim) {
    if (slot >= count_) {
        if (slot >= capacity_) {
            size_t target = std::max<size_t>(64, slot + 1);
            size_t nc = capacity_ == 0 ? 64 : capacity_;
            while (nc < target) nc *= 2;
            grow_to(nc);
        }
        count_ = slot + 1;
    }
    float* dst = data_ + static_cast<size_t>(slot) * stride_floats_;
    std::memset(dst, 0, stride_floats_ * sizeof(float));
    std::memcpy(dst, vec, std::min(dim, dim_) * sizeof(float));
}

bool avx2_supported_at_compile_time() {
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

float dot_product_scalar(const float* a, const float* b, size_t dim) {
    float acc = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

float l2_squared_scalar(const float* a, const float* b, size_t dim) {
    float acc = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float d = a[i] - b[i];
        acc += d * d;
    }
    return acc;
}

float dot_product_simd(const float* a, const float* b, size_t dim) {
#if defined(__AVX2__)
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 va0 = _mm256_loadu_ps(a + i);
        __m256 vb0 = _mm256_loadu_ps(b + i);
        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
#if defined(__FMA__)
        sum0 = _mm256_fmadd_ps(va0, vb0, sum0);
        sum1 = _mm256_fmadd_ps(va1, vb1, sum1);
#else
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(va0, vb0));
        sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(va1, vb1));
#endif
    }
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
        sum0 = _mm256_fmadd_ps(va, vb, sum0);
#else
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(va, vb));
#endif
    }
    __m256 total = _mm256_add_ps(sum0, sum1);
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, total);
    float acc = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < dim; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
#else
    return dot_product_scalar(a, b, dim);
#endif
}

float l2_squared_simd(const float* a, const float* b, size_t dim) {
#if defined(__AVX2__)
    __m256 sum0 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 diff = _mm256_sub_ps(va, vb);
#if defined(__FMA__)
        sum0 = _mm256_fmadd_ps(diff, diff, sum0);
#else
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(diff, diff));
#endif
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, sum0);
    float acc = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        acc += d * d;
    }
    return acc;
#else
    return l2_squared_scalar(a, b, dim);
#endif
}

void normalize_vector(const float* src, float* dst, size_t dim) {
    float norm_sq = dot_product_simd(src, src, dim);
    float inv = (norm_sq > 1e-12f) ? (1.0f / std::sqrt(norm_sq)) : 1.0f;
    for (size_t i = 0; i < dim; ++i) {
        dst[i] = src[i] * inv;
    }
}

}  // namespace bitvecdb
