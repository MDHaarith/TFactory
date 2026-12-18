#pragma once
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace xe_detail {

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.1")))
inline void pack_group_544_split(std::uint8_t* dstScales, std::uint8_t* dstPayloads, const std::uint8_t* srcGroup) {
    alignas(16) std::uint8_t tmp[544];
    const auto* in = reinterpret_cast<const __m128i*>(srcGroup);
    auto* out = reinterpret_cast<__m128i*>(tmp);
    if ((reinterpret_cast<std::uintptr_t>(srcGroup) & 15u) == 0u) {
        for (int i = 0; i < 34; ++i) {
            _mm_store_si128(out + i, _mm_stream_load_si128(const_cast<__m128i*>(in + i)));
        }
    } else {
        for (int i = 0; i < 34; ++i) {
            _mm_store_si128(out + i, _mm_loadu_si128(in + i));
        }
    }

    alignas(16) std::uint16_t scales[16];
    for (int b = 0; b < 16; ++b) {
        std::memcpy(&scales[b], tmp + b * 34, 2);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dstScales),
                     _mm_load_si128(reinterpret_cast<const __m128i*>(scales)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dstScales + 16),
                     _mm_load_si128(reinterpret_cast<const __m128i*>(scales + 8)));

    for (int b = 0; b < 16; ++b) {
        const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp + b * 34 + 2));
        const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp + b * 34 + 18));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dstPayloads + b * 16), p0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dstPayloads + 256 + b * 16), p1);
    }
}

__attribute__((target("sse4.1")))
inline void pack_group_544(std::uint8_t* dstGroup, const std::uint8_t* srcGroup) {
    pack_group_544_split(dstGroup, dstGroup + 32, srcGroup);
}
#else
inline void pack_group_544_split(std::uint8_t* dstScales, std::uint8_t* dstPayloads, const std::uint8_t* srcGroup) {
    constexpr std::size_t scaleBytes = 2;
    constexpr std::size_t quantBytes = 32;
    constexpr std::size_t blockBytes = scaleBytes + quantBytes; // 34
    constexpr std::size_t groupBlocks = 16;
    constexpr std::size_t sliceBytes = 16;
    constexpr std::size_t planeBytes = groupBlocks * sliceBytes;   // 256

    for (std::size_t b = 0; b < groupBlocks; ++b) {
        std::memcpy(dstScales + b * scaleBytes, srcGroup + b * blockBytes, scaleBytes);
    }
    for (std::size_t p = 0; p < 2; ++p) {
        std::uint8_t* dstPlane = dstPayloads + p * planeBytes;
        const std::uint8_t* srcPlane = srcGroup + scaleBytes + p * sliceBytes;
        for (std::size_t b = 0; b < groupBlocks; ++b) {
            std::memcpy(dstPlane + b * sliceBytes, srcPlane + b * blockBytes, sliceBytes);
        }
    }
}

inline void pack_group_544(std::uint8_t* dstGroup, const std::uint8_t* srcGroup) {
    pack_group_544_split(dstGroup, dstGroup + 32, srcGroup);
}
#endif

} // namespace xe_detail

// Dedicated 64B-aligned K=1024 layout keeping exact 1088 B/row:
// [0..63]: 64B combined scale headers (g0 scales [0..31], g1 scales [32..63])
// [64..575]: 512B g0 quantized planes (aligned 64B), [576..1087]: 512B g1 planes (aligned 64B).
inline void xe_pack_q8_rows_1024_aligned(void* destination, const void* source,
                                         std::size_t rowBegin, std::size_t rowEnd) {
    constexpr std::size_t rowBytes = 1088;
    constexpr std::size_t groupBytes = 544;
    if (rowBegin >= rowEnd) return;
    assert(destination != nullptr && source != nullptr && destination != source);

    const auto* src = static_cast<const std::uint8_t*>(source) + rowBegin * rowBytes;
    auto* dst = static_cast<std::uint8_t*>(destination) + rowBegin * rowBytes;
    const std::size_t nRows = rowEnd - rowBegin;

    for (std::size_t r = 0; r < nRows; ++r) {
        const std::uint8_t* sRow = src + r * rowBytes;
        std::uint8_t* dRow = dst + r * rowBytes;
        xe_detail::pack_group_544_split(dRow,      dRow + 64,  sRow);
        xe_detail::pack_group_544_split(dRow + 32, dRow + 576, sRow + groupBytes);
    }
}

// Transposes Q8_0 weights within each row in 16-block (512-element, 544-byte) groups:
// 32 bytes of fp16 scales in block order followed by two 256-byte planes, where
// plane p gathers quantized bytes [2 + 16*p, 17 + 16*p] from all 16 consecutive blocks.
inline void xe_pack_q8_rows(void* destination, const void* source,
                            std::size_t rowBegin, std::size_t rowEnd, std::size_t cols) {
    constexpr std::size_t groupWeights = 512;
    constexpr std::size_t groupBytes = 544;
    if (rowBegin >= rowEnd || cols == 0) return;
    assert(cols % groupWeights == 0);
    assert(destination != nullptr && source != nullptr && destination != source);

    const std::size_t groupsPerRow = cols / groupWeights;
    const std::size_t rowBytes = groupsPerRow * groupBytes;
    const auto* src = static_cast<const std::uint8_t*>(source) + rowBegin * rowBytes;
    auto* dst = static_cast<std::uint8_t*>(destination) + rowBegin * rowBytes;
    const std::size_t totalGroups = (rowEnd - rowBegin) * groupsPerRow;

    for (std::size_t g = 0; g < totalGroups; ++g) {
        xe_detail::pack_group_544(dst + g * groupBytes, src + g * groupBytes);
    }
}

// Interleaves gate and up rows into consecutive row pairs: [gate row r, up row r].
inline void xe_pack_q8_interleaved(void* destination, const void* gateSource, const void* upSource,
                                   std::size_t rowBegin, std::size_t rowEnd, std::size_t cols) {
    constexpr std::size_t groupWeights = 512;
    constexpr std::size_t groupBytes = 544;
    if (rowBegin >= rowEnd || cols == 0) return;
    assert(cols % groupWeights == 0);
    assert(destination != nullptr && gateSource != nullptr && upSource != nullptr);

    const std::size_t groupsPerRow = cols / groupWeights;
    const std::size_t rowBytes = groupsPerRow * groupBytes;
    const auto* gateSrc = static_cast<const std::uint8_t*>(gateSource);
    const auto* upSrc = static_cast<const std::uint8_t*>(upSource);
    auto* dst = static_cast<std::uint8_t*>(destination);

    for (std::size_t r = rowBegin; r < rowEnd; ++r) {
        const std::size_t srcOff = r * rowBytes;
        const std::size_t dstOff = (2 * r) * rowBytes;
        for (std::size_t g = 0; g < groupsPerRow; ++g) {
            xe_detail::pack_group_544(dst + dstOff + g * groupBytes,
                                      gateSrc + srcOff + g * groupBytes);
        }
        for (std::size_t g = 0; g < groupsPerRow; ++g) {
            xe_detail::pack_group_544(dst + dstOff + rowBytes + g * groupBytes,
                                      upSrc + srcOff + g * groupBytes);
        }
    }
}
