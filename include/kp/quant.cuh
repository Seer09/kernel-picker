// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <cstring>

// GGML block formats, reproduced bit-exactly so kernels can consume tensors
// straight out of a GGUF file with no repacking.

namespace kp {

constexpr int QK_K = 256;  // Q4_K super-block: 256 weights
constexpr int QK8 = 32;    // q8_0 / q8_1 block: 32 weights

// Q4_K: 4.5 bits/weight. One fp16 super-scale, one fp16 super-min, eight 6-bit
// scales and eight 6-bit mins packed into 12 bytes, and 256 4-bit quants.
struct block_q4_K {
  uint16_t d;      // fp16: super-block scale for the quantized scales
  uint16_t dmin;   // fp16: super-block scale for the quantized mins
  uint8_t scales[12];
  uint8_t qs[128];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

// q8_1: the activation vector, in llama.cpp's layout so a row of weights can be
// checked against its reference without repacking. `s` is the block's scaled sum
// (d * sum(qs)); it is written for that compatibility and nothing here reads it --
// the row dots fold the Q4_K minimum term per block instead, one multiply per 32
// weights, which keeps the inner loop a straight dp4a chain.
struct block_q8_1 {
  uint16_t d;  // fp16: scale
  uint16_t s;  // fp16: d * sum(qs)
  int8_t qs[32];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");

// IEEE-754 half -> float, written out so host reference code needs no CUDA.
__host__ __device__ inline float HalfToFloat(uint16_t h) {
  const uint32_t sign = (h >> 15) & 1u;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  if (exp == 0) {
    // zero and subnormals: value is mant * 2^-24, exact in fp32
    const float v = static_cast<float>(mant) * 5.9604644775390625e-8f;
    return sign ? -v : v;
  }
  const uint32_t bits = (sign << 31) |
                        ((exp == 31) ? 0x7F800000u : ((exp + 112) << 23)) |
                        (mant << 13);
  float v = 0.0f;
  std::memcpy(&v, &bits, 4);
  return v;
}

// float -> IEEE-754 binary16 bits, round-to-nearest-even. Written out so the
// device kernels and the host reference produce bit-identical scales without
// depending on cuda_fp16.h conversions.
__host__ __device__ inline std::uint16_t FloatToHalfBits(float v) {
  std::uint32_t x;
  std::memcpy(&x, &v, 4);
  const std::uint32_t sign = (x >> 16) & 0x8000u;
  const std::uint32_t exp32 = (x >> 23) & 0xFFu;
  const std::uint32_t mant32 = x & 0x7FFFFFu;
  if (exp32 == 0xFFu) return static_cast<std::uint16_t>(sign | 0x7C00u);
  const std::int32_t e = static_cast<std::int32_t>(exp32) - 112;
  if (e >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return static_cast<std::uint16_t>(sign);
    const std::uint32_t m0 = mant32 | 0x800000u;
    const int shift = 14 - e;
    std::uint32_t m = m0 >> shift;
    const std::uint32_t rem = m0 & ((1u << shift) - 1u);
    const std::uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (m & 1u) != 0u)) ++m;
    return static_cast<std::uint16_t>(sign | m);
  }
  std::uint32_t m = mant32 >> 13;
  const std::uint32_t rem = mant32 & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) ++m;
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(e) << 10) | m);
}

// The 6-bit scale/min unpacking for Q4_K. Verbatim from the GGML layout:
// scales 0..3 and mins 0..3 live in the low 6 bits; scales/mins 4..7 use the
// high 2 bits of the first four bytes as their upper 2 bits.
__host__ __device__ inline void GetScaleMinK4(int j, const uint8_t* q, uint8_t* d,
                                              uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

}  // namespace kp
