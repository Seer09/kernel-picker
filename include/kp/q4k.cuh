// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kp/quant.cuh"

#include <cstring>

#include <cuda_fp16.h>

namespace kp {

__device__ __forceinline__ float H2F(uint16_t h) {
  return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ uint16_t F2H(float f) {
  __half h = __float2half(f);
  uint16_t r;
  std::memcpy(&r, &h, 2);
  return r;
}

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float WarpSumAll(float v) {
  v = WarpSum(v);
  return __shfl_sync(0xffffffffu, v, 0);
}

// One lane's share of one Q4_K super-block, fp32 math.
// lane -> group g = lane/8 (0..3), sub = lane%8: 4 bytes of qs = 8 weights.
__device__ __forceinline__ float Q4KBlockF32(const block_q4_K* __restrict__ blk,
                                             const float* __restrict__ x, int kbase,
                                             int lane) {
  const int g = lane >> 3;
  const int sub = lane & 7;
  const uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + g * 32 + sub * 4);
  uint8_t sc0, mm0, sc1, mm1;
  GetScaleMinK4(2 * g, blk->scales, &sc0, &mm0);
  GetScaleMinK4(2 * g + 1, blk->scales, &sc1, &mm1);
  const float d = H2F(blk->d);
  const float dmin = H2F(blk->dmin);
  const float d1 = d * sc0, m1 = dmin * mm0;
  const float d2 = d * sc1, m2 = dmin * mm1;
  const int i0 = sub * 4;
  const int kk = kbase + g * 64;  // group g covers elements kk..kk+63
  const float* xl = x + kk + i0;
  const float* xh = x + kk + 32 + i0;
  float acc = 0.0f;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    acc += (d1 * static_cast<float>((pk >> (8 * t)) & 0xF) - m1) * xl[t];
    acc += (d2 * static_cast<float>((pk >> (8 * t + 4)) & 0xF) - m2) * xh[t];
  }
  return acc;
}

// Same share, with 4-bit weights and int8 activations combined by dp4a.
__device__ __forceinline__ float Q4KBlockDp4a(const block_q4_K* __restrict__ blk,
                                              const block_q8_1* __restrict__ xq,
                                              int blk_index, int lane) {
  const int g = lane >> 3;
  const int sub = lane & 7;
  const uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + g * 32 + sub * 4);
  uint8_t sc0, mm0, sc1, mm1;
  GetScaleMinK4(2 * g, blk->scales, &sc0, &mm0);
  GetScaleMinK4(2 * g + 1, blk->scales, &sc1, &mm1);
  const float d = H2F(blk->d);
  const float dmin = H2F(blk->dmin);
  const float d1 = d * sc0, m1 = dmin * mm0;
  const float d2 = d * sc1, m2 = dmin * mm1;
  const int i0 = sub * 4;
  const block_q8_1* xb = xq + blk_index * 8 + 2 * g;  // sub-blocks 2g and 2g+1
  const int32_t xl = *reinterpret_cast<const int32_t*>(xb->qs + i0);
  const int32_t xh = *reinterpret_cast<const int32_t*>(xb[1].qs + i0);
  const int wl = static_cast<int>(pk & 0x0F0F0F0Fu);
  const int wh = static_cast<int>((pk >> 4) & 0x0F0F0F0Fu);
  const int dl = __dp4a(wl, xl, 0);
  const int dh = __dp4a(wh, xh, 0);
  // This lane owns only 4 of the sub-block's 32 elements, so the minimum term
  // must use this lane's PARTIAL activation sum, not the block total: dp4a
  // against a vector of ones gives that sum for free.
  const int sl = __dp4a(0x01010101, xl, 0);
  const int sh = __dp4a(0x01010101, xh, 0);
  const float dxl = H2F(xb->d);
  const float dxh = H2F(xb[1].d);
  return dxl * (d1 * static_cast<float>(dl) - m1 * static_cast<float>(sl)) +
         dxh * (d2 * static_cast<float>(dh) - m2 * static_cast<float>(sh));
}

// One output row of a Q4_K matvec, cooperatively by a warp. The result is
// valid in every lane.
__device__ __forceinline__ float Q4KRowDot(const block_q4_K* __restrict__ row,
                                           const float* __restrict__ x, int nb, int lane) {
  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) acc += Q4KBlockF32(row + b, x, b * QK_K, lane);
  return WarpSumAll(acc);
}

}  // namespace kp
