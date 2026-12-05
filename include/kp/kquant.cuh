// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kp/quant.cuh"
#include "kp/gguf.cuh"

#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

namespace kp {

// Q8_0: 32 values, fp16 scale + 32 int8.  Since d = amax/127 the int8 values
// *are* the dequantised values divided by d, so a dot product can stay integer.
struct block_q8_0 {
  std::uint16_t d;
  std::int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

// Q6_K: 256 values as 4-bit lows + 2-bit highs, 16 signed 8-bit scales, fp16 d.
struct block_q6_K {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  std::uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");

__device__ __forceinline__ float H2Fq(std::uint16_t h) {
  return __half2float(*reinterpret_cast<const __half*>(&h));
}

// A plain 32-bit load is not safe on these blocks: q8_0 is 34 bytes and q6_K is
// 210 bytes, so neither row stride is a multiple of 4 and half the blocks land
// on a 2-byte boundary. Everything here is at least 2-byte aligned, so two
// half-word loads are correct where one word load would fault.
__device__ __forceinline__ std::uint32_t LoadU32(const std::uint8_t* p) {
  const std::uint32_t lo = *reinterpret_cast<const std::uint16_t*>(p);
  const std::uint32_t hi = *reinterpret_cast<const std::uint16_t*>(p + 2);
  return lo | (hi << 16);
}

__device__ __forceinline__ float WarpSumQ(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// ---- Q4_K row dot, int8 x int8 via dp4a --------------------------------
// Same lane map as the sweep kernel in ops_matvec.cu: lane (g, sub) owns 4
// bytes of qs, which is 8 weights and the two 32-value activation blocks that
// cover them. Written out here so the decode runner stays independent of the
// benchmark harness; `kp qcheck` holds it to an fp64 reference.
__device__ __forceinline__ float Q4KRowDotQ(const block_q4_K* __restrict__ row,
                                            const block_q8_1* __restrict__ xq, int nb,
                                            int lane) {
  const int g = lane >> 3;
  const int sub = lane & 7;
  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const block_q4_K* w = row + b;
    const block_q8_1* a0 = xq + 8 * b + 2 * g;  // super-block b, half 2g
    const block_q8_1* a1 = a0 + 1;
    const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
        w->qs + g * 32 + sub * 4);
    const int bl = *reinterpret_cast<const int*>(a0->qs + sub * 4);
    const int bh = *reinterpret_cast<const int*>(a1->qs + sub * 4);
    const int lo = __dp4a(static_cast<int>(packed & 0x0F0F0F0Fu), bl, 0);
    const int hi = __dp4a(static_cast<int>((packed >> 4) & 0x0F0F0F0Fu), bh, 0);
    int slo = __dp4a(0x01010101, bl, 0);
    int shi = __dp4a(0x01010101, bh, 0);
    std::uint8_t sc0, m0, sc1, m1;
    GetScaleMinK4(2 * g, w->scales, &sc0, &m0);
    GetScaleMinK4(2 * g + 1, w->scales, &sc1, &m1);
    const float da0 = H2Fq(a0->d), da1 = H2Fq(a1->d);
    const float d = H2Fq(w->d), dmin = H2Fq(w->dmin);
    acc += d * (static_cast<float>(sc0) * da0 * static_cast<float>(lo) +
                static_cast<float>(sc1) * da1 * static_cast<float>(hi));
    acc -= dmin * (static_cast<float>(m0) * da0 * static_cast<float>(slo) +
                   static_cast<float>(m1) * da1 * static_cast<float>(shi));
  }
  return WarpSumQ(acc);
}

// ---- Q8_0 row dot, int8 x int8 via dp4a --------------------------------
__device__ __forceinline__ float Q8_0RowDot(const block_q8_0* __restrict__ row,
                                             const block_q8_1* __restrict__ xq, int nb,
                                             int lane) {
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const block_q8_0* w = row + b;
    const block_q8_1* a = xq + b;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int wv = static_cast<int>(LoadU32(reinterpret_cast<const std::uint8_t*>(w->qs) + 4 * i));
      const int av = *reinterpret_cast<const int*>(a->qs + 4 * i);
      s = __dp4a(wv, av, s);
    }
    acc += H2Fq(w->d) * H2Fq(a->d) * static_cast<float>(s);
  }
  return WarpSumQ(acc);
}

// ---- Q6_K row dot ------------------------------------------------------
// Each lane owns 8 of a 16-value group, so a lane pair shares one scale. The
// 6-bit values are rebuilt as unsigned bytes with the same two-load, two-mask
// trick that Q4_K uses, which keeps the MAC count on IDP.4A. The -32 zero point
// is folded out with a second dp4a against ones, exactly as in Q4_K.
__device__ __forceinline__ float Q6KRowDot(const block_q6_K* __restrict__ row,
                                           const block_q8_1* __restrict__ xq, int nb,
                                           int lane) {
  const int g = lane >> 1;        // group 0..15 within the block
  const int half = lane & 1;      // which 8 of the group's 16 values
  const int jj = g >> 3;          // 0 for the first 128 values, 1 for the rest
  const int q = (g >> 1) & 3;     // which of the four 32-value quadrants
  const int gh = g & 1;           // first or second 16-value half of the quadrant
  const int l0 = gh * 16 + half * 8;
  const int ql_off = jj * 64 + (q & 1) * 32 + l0;
  const int qh_off = jj * 32 + l0;
  const int shift = 2 * q;
  const bool high_nibble = (q >= 2);
  const int e0 = jj * 128 + q * 32 + l0;  // element offset inside the block
  const int sbase = jj * 8 + q * 2 + gh;
  const bool even = (half == 0);

  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const block_q6_K* w = row + b;
    const std::uint32_t ql0 = LoadU32(w->ql + ql_off);
    const std::uint32_t ql1 = LoadU32(w->ql + ql_off + 4);
    const std::uint32_t qh0 = LoadU32(w->qh + qh_off);
    const std::uint32_t qh1 = LoadU32(w->qh + qh_off + 4);
    const std::uint32_t lo0 = high_nibble ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu);
    const std::uint32_t lo1 = high_nibble ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu);
    const std::uint32_t wv0 = lo0 | (((qh0 >> shift) & 0x03030303u) << 4);
    const std::uint32_t wv1 = lo1 | (((qh1 >> shift) & 0x03030303u) << 4);

    // The activation's 32-value block covers e0..e0+7 contiguously.
    const int ablk = (b * QK_K + e0) >> 5;
    const int aoff = (b * QK_K + e0) & 31;
    const block_q8_1* a = xq + ablk;
    const int a0 = *reinterpret_cast<const int*>(a->qs + aoff);
    const int a1 = *reinterpret_cast<const int*>(a->qs + aoff + 4);
    int s = __dp4a(static_cast<int>(wv0), a0, 0);
    s = __dp4a(static_cast<int>(wv1), a1, s);
    s -= 32 * (__dp4a(0x01010101, a0, 0) + __dp4a(0x01010101, a1, 0));

    const float both = static_cast<float>(s) + __shfl_xor_sync(0xffffffffu,
                                                              static_cast<float>(s), 1);
    if (even) {
      acc += H2Fq(w->d) * H2Fq(a->d) * static_cast<float>(w->scales[sbase]) * both;
    }
  }
  return WarpSumQ(acc);
}

// ---- small formats -----------------------------------------------------
__device__ __forceinline__ float F32RowDot(const float* __restrict__ row,
                                           const float* __restrict__ x, int K, int lane) {
  float acc = 0.0f;
  for (int i = lane; i < K; i += 32) acc += row[i] * x[i];
  return WarpSumQ(acc);
}

__device__ __forceinline__ float F16RowDot(const std::uint16_t* __restrict__ row,
                                           const float* __restrict__ x, int K, int lane) {
  float acc = 0.0f;
  for (int i = lane; i < K; i += 32) acc += H2Fq(row[i]) * x[i];
  return WarpSumQ(acc);
}

// Dequantise one row to fp32 (embedding lookup).
__device__ __forceinline__ void DequantRow(const std::uint8_t* __restrict__ row,
                                           GgmlType type, int K, float* __restrict__ out,
                                           int tid, int nthr) {
  if (type == GgmlType::F32) {
    const float* p = reinterpret_cast<const float*>(row);
    for (int i = tid; i < K; i += nthr) out[i] = p[i];
  } else if (type == GgmlType::F16) {
    const std::uint16_t* p = reinterpret_cast<const std::uint16_t*>(row);
    for (int i = tid; i < K; i += nthr) out[i] = H2Fq(p[i]);
  } else if (type == GgmlType::Q8_0) {
    const block_q8_0* p = reinterpret_cast<const block_q8_0*>(row);
    for (int b = tid; b < K / 32; b += nthr) {
      const float d = H2Fq(p[b].d);
      for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * static_cast<float>(p[b].qs[i]);
    }
  } else if (type == GgmlType::Q4_K) {
    const block_q4_K* p = reinterpret_cast<const block_q4_K*>(row);
    for (int b = tid; b < K / QK_K; b += nthr) {
      const block_q4_K* blk = p + b;
      const float d = H2Fq(blk->d), dmin = H2Fq(blk->dmin);
      for (int g = 0; g < 4; ++g) {
        std::uint8_t sc0, mm0, sc1, mm1;
        GetScaleMinK4(2 * g, blk->scales, &sc0, &mm0);
        GetScaleMinK4(2 * g + 1, blk->scales, &sc1, &mm1);
        for (int i = 0; i < 32; ++i) {
          const int qq = blk->qs[g * 32 + i];
          out[b * QK_K + g * 64 + i] = d * sc0 * (qq & 0xF) - dmin * mm0;
          out[b * QK_K + g * 64 + 32 + i] = d * sc1 * (qq >> 4) - dmin * mm1;
        }
      }
    }
  } else if (type == GgmlType::Q6_K) {
    const block_q6_K* p = reinterpret_cast<const block_q6_K*>(row);
    for (int b = tid; b < K / QK_K; b += nthr) {
      const block_q6_K* blk = p + b;
      const float d = H2Fq(blk->d);
      for (int pass = 0; pass < 2; ++pass) {
        const int o = pass * 64;
        const int ob = pass * 32;
        const int sc = pass * 8;
        for (int l = 0; l < 32; ++l) {
          const int is = l >> 4;
          const int q1 = static_cast<int>((blk->ql[o + l] & 0xF) |
                                          (((blk->qh[ob + l] >> 0) & 3) << 4)) - 32;
          const int q2 = static_cast<int>((blk->ql[o + 32 + l] & 0xF) |
                                          (((blk->qh[ob + l] >> 2) & 3) << 4)) - 32;
          const int q3 = static_cast<int>((blk->ql[o + l] >> 4) |
                                          (((blk->qh[ob + l] >> 4) & 3) << 4)) - 32;
          const int q4 = static_cast<int>((blk->ql[o + 32 + l] >> 4) |
                                          (((blk->qh[ob + l] >> 6) & 3) << 4)) - 32;
          const int e = b * QK_K + pass * 128;
          out[e + l] = d * static_cast<float>(blk->scales[sc + is]) * static_cast<float>(q1);
          out[e + l + 32] =
              d * static_cast<float>(blk->scales[sc + is + 2]) * static_cast<float>(q2);
          out[e + l + 64] =
              d * static_cast<float>(blk->scales[sc + is + 4]) * static_cast<float>(q3);
          out[e + l + 96] =
              d * static_cast<float>(blk->scales[sc + is + 6]) * static_cast<float>(q4);
        }
      }
    }
  }
}

}  // namespace kp
