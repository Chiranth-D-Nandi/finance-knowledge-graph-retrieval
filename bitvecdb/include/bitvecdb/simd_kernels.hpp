#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace bitvecdb {

// 32-byte aligned contiguous vector arena for AVX2/FMA SIMD scans.
class AlignedVectorArena {
public:
    AlignedVectorArena() = default;
    ~AlignedVectorArena();

    AlignedVectorArena(const AlignedVectorArena&) = delete;
    AlignedVectorArena& operator=(const AlignedVectorArena&) = delete;
    AlignedVectorArena(AlignedVectorArena&& other) noexcept;
    AlignedVectorArena& operator=(AlignedVectorArena&& other) noexcept;

    void configure(size_t dim);
    size_t dim() const { return dim_; }
    size_t stride_floats() const { return stride_floats_; }
    size_t size() const { return count_; }

    // Appends normalized or raw vector, returning its internal slot index.
    uint32_t push_back(const float* vec, size_t dim);
    void overwrite(uint32_t slot, const float* vec, size_t dim);

    const float* get(uint32_t slot) const {
        return data_ + static_cast<size_t>(slot) * stride_floats_;
    }

    void clear();
    AlignedVectorArena clone() const;

private:
    float* data_ = nullptr;
    size_t dim_ = 0;
    size_t stride_floats_ = 0; // padded to multiple of 8 floats (32 bytes)
    size_t count_ = 0;
    size_t capacity_ = 0;

    void grow_to(size_t new_cap);
};

// SIMD distance / similarity kernels (compile-time AVX2+FMA with clean scalar fallback)
bool avx2_supported_at_compile_time();

float dot_product_scalar(const float* a, const float* b, size_t dim);
float l2_squared_scalar(const float* a, const float* b, size_t dim);

float dot_product_simd(const float* a, const float* b, size_t dim);
float l2_squared_simd(const float* a, const float* b, size_t dim);
void normalize_vector(const float* src, float* dst, size_t dim);

}  // namespace bitvecdb
