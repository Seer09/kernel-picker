// SPDX-License-Identifier: Apache-2.0
#include "kp/gemv.cuh"
#include "kp/kquant.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace kp {
namespace {

constexpr int kWarpsPerBlock = 8;

__device__ __forceinline__ std::uint16_t F2Hb(float v) {
  return FloatToHalfBits(v);
}

// One warp per 32-value block: max-abs, scale, then 32 int8 quants. `s` keeps
// the block sum so the Q4_K path can fold its minimum term into one multiply.
__global__ void QuantizeQ8_1Kernel(const float* __restrict__ x, block_q8_1* __restrict__ out,
                                   int k) {
  const int b = blockIdx.x;
  const int lane = threadIdx.x;
  const float v = x[b * 32 + lane];
  float amax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float d = amax / 127.0f;
  const float id = (amax > 0.0f) ? 1.0f / d : 0.0f;
  const int q = max(-127, min(127, static_cast<int>(lrintf(v * id))));
  out[b].qs[lane] = static_cast<std::int8_t>(q);
  int sum = __shfl_xor_sync(0xffffffffu, q, 16);
  sum += __shfl_xor_sync(0xffffffffu, sum, 8);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  if (lane == 0) {
    out[b].d = F2Hb(d);
    out[b].s = F2Hb(d * static_cast<float>(sum));
  }
}

template <GgmlType kT>
__global__ void GemvKernel(const std::uint8_t* __restrict__ w, long long row_bytes,
                           const block_q8_1* __restrict__ xq, const float* __restrict__ xf,
                           const float* __restrict__ bias, float* __restrict__ y, int M,
                           int K, int accumulate) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  // One block per kWarpsPerBlock rows, and no row loop: the loop version keeps its state
  // live across iterations and needs 64 registers instead of 41-58, which drops occupancy
  // from 8 blocks per SM to 4 and costs 3.7-4.4% (measured with KP_AB=2, 124/128 pairs).
  const int row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= M) return;
  const std::uint8_t* rowp = w + static_cast<long long>(row) * row_bytes;
  float dot;
  if constexpr (kT == GgmlType::Q4_K) {
    dot = Q4KRowDotQ(reinterpret_cast<const block_q4_K*>(rowp), xq, K / QK_K, lane);
  } else if constexpr (kT == GgmlType::Q6_K) {
    dot = Q6KRowDot(reinterpret_cast<const block_q6_K*>(rowp), xq, K / QK_K, lane);
  } else if constexpr (kT == GgmlType::Q8_0) {
    dot = Q8_0RowDot(reinterpret_cast<const block_q8_0*>(rowp), xq, K / 32, lane);
  } else if constexpr (kT == GgmlType::F16) {
    dot = F16RowDot(reinterpret_cast<const std::uint16_t*>(rowp), xf, K, lane);
  } else {
    dot = F32RowDot(reinterpret_cast<const float*>(rowp), xf, K, lane);
  }
  if (lane == 0) {
    float v = dot;
    if (bias != nullptr) v += bias[row];
    if (accumulate != 0) v += y[row];
    y[row] = v;
  }
}

__global__ void DequantRowKernel(const std::uint8_t* __restrict__ row, GgmlType type, int K,
                                 float* __restrict__ out) {
  DequantRow(row, type, K, out, threadIdx.x, blockDim.x);
}

std::uint16_t HostF2H(float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) |
                                    ((bits >> 13) & 0x3FFu));
}

void HostDequant(GgmlType t, const std::uint8_t* row, int K, std::vector<double>* w) {
  w->assign(static_cast<std::size_t>(K), 0.0);
  if (t == GgmlType::F32) {
    const float* p = reinterpret_cast<const float*>(row);
    for (int i = 0; i < K; ++i) (*w)[i] = p[i];
  } else if (t == GgmlType::F16) {
    const std::uint16_t* p = reinterpret_cast<const std::uint16_t*>(row);
    for (int i = 0; i < K; ++i) (*w)[i] = HalfToFloat(p[i]);
  } else if (t == GgmlType::Q8_0) {
    const block_q8_0* p = reinterpret_cast<const block_q8_0*>(row);
    for (int b = 0; b < K / 32; ++b) {
      const double d = HalfToFloat(p[b].d);
      for (int i = 0; i < 32; ++i) (*w)[b * 32 + i] = d * static_cast<double>(p[b].qs[i]);
    }
  } else if (t == GgmlType::Q4_K) {
    const block_q4_K* p = reinterpret_cast<const block_q4_K*>(row);
    for (int b = 0; b < K / QK_K; ++b) {
      const double d = HalfToFloat(p[b].d), dmin = HalfToFloat(p[b].dmin);
      for (int g = 0; g < 4; ++g) {
        std::uint8_t s0, m0, s1, m1;
        GetScaleMinK4(2 * g, p[b].scales, &s0, &m0);
        GetScaleMinK4(2 * g + 1, p[b].scales, &s1, &m1);
        for (int i = 0; i < 32; ++i) {
          const int qq = p[b].qs[g * 32 + i];
          (*w)[b * QK_K + g * 64 + i] = d * s0 * (qq & 0xF) - dmin * m0;
          (*w)[b * QK_K + g * 64 + 32 + i] = d * s1 * (qq >> 4) - dmin * m1;
        }
      }
    }
  } else if (t == GgmlType::Q6_K) {
    const block_q6_K* p = reinterpret_cast<const block_q6_K*>(row);
    for (int b = 0; b < K / QK_K; ++b) {
      const double d = HalfToFloat(p[b].d);
      for (int pass = 0; pass < 2; ++pass) {
        const std::uint8_t* ql = p[b].ql + pass * 64;
        const std::uint8_t* qh = p[b].qh + pass * 32;
        const std::int8_t* sc = p[b].scales + pass * 8;
        for (int l = 0; l < 32; ++l) {
          const int is = l >> 4;
          const int e = b * QK_K + pass * 128;
          const int q1 = static_cast<int>((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32;
          const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
          const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
          const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
          (*w)[e + l] = d * sc[is] * q1;
          (*w)[e + l + 32] = d * sc[is + 2] * q2;
          (*w)[e + l + 64] = d * sc[is + 4] * q3;
          (*w)[e + l + 96] = d * sc[is + 6] * q4;
        }
      }
    }
  }
}

}  // namespace

void LaunchQuantize(const float* x, block_q8_1* out, int k, cudaStream_t stream) {
  QuantizeQ8_1Kernel<<<k / 32, 32, 0, stream>>>(x, out, k);
}

void LaunchGemv(const GemvArgs& a, cudaStream_t stream) {
  const int rows_per_block = kWarpsPerBlock;
  const int blocks = (a.M + rows_per_block - 1) / rows_per_block;
  const long long rb = static_cast<long long>(RowBytes(a.type, a.K));
  const dim3 grid(blocks);
  const dim3 block(32 * rows_per_block);
  const int acc = a.accumulate ? 1 : 0;
  switch (a.type) {
    case GgmlType::Q4_K:
      GemvKernel<GgmlType::Q4_K><<<grid, block, 0, stream>>>(reinterpret_cast<const std::uint8_t*>(a.w), rb, a.xq, a.xf, a.bias,
                                                            a.y, a.M, a.K, acc);
      break;
    case GgmlType::Q6_K:
      GemvKernel<GgmlType::Q6_K><<<grid, block, 0, stream>>>(reinterpret_cast<const std::uint8_t*>(a.w), rb, a.xq, a.xf, a.bias,
                                                            a.y, a.M, a.K, acc);
      break;
    case GgmlType::Q8_0:
      GemvKernel<GgmlType::Q8_0><<<grid, block, 0, stream>>>(reinterpret_cast<const std::uint8_t*>(a.w), rb, a.xq, a.xf, a.bias,
                                                            a.y, a.M, a.K, acc);
      break;
    case GgmlType::F16:
      GemvKernel<GgmlType::F16><<<grid, block, 0, stream>>>(reinterpret_cast<const std::uint8_t*>(a.w), rb, a.xq, a.xf, a.bias, a.y,
                                                           a.M, a.K, acc);
      break;
    default:
      GemvKernel<GgmlType::F32><<<grid, block, 0, stream>>>(reinterpret_cast<const std::uint8_t*>(a.w), rb, a.xq, a.xf, a.bias, a.y,
                                                           a.M, a.K, acc);
      break;
  }
}

namespace {

__device__ __forceinline__ float RowDotAny(int type, const std::uint8_t* rowp,
                                           const block_q8_1* xq, const float* xf, int K,
                                           int lane) {
  switch (static_cast<GgmlType>(type)) {
    case GgmlType::Q4_K:
      return Q4KRowDotQ(reinterpret_cast<const block_q4_K*>(rowp), xq, K / QK_K, lane);
    case GgmlType::Q6_K:
      return Q6KRowDot(reinterpret_cast<const block_q6_K*>(rowp), xq, K / QK_K, lane);
    case GgmlType::Q8_0:
      return Q8_0RowDot(reinterpret_cast<const block_q8_0*>(rowp), xq, K / 32, lane);
    case GgmlType::F16:
      return F16RowDot(reinterpret_cast<const std::uint16_t*>(rowp), xf, K, lane);
    default:
      return F32RowDot(reinterpret_cast<const float*>(rowp), xf, K, lane);
  }
}

__global__ void Gemv3Kernel(const void* w0, long long rb0, int t0, int m0, const float* b0,
                            float* y0, int acc0, const void* w1, long long rb1, int t1,
                            int m1, const float* b1, float* y1, int acc1, const void* w2,
                            long long rb2, int t2, int m2, const float* b2, float* y2,
                            int acc2, const block_q8_1* __restrict__ xq,
                            const float* __restrict__ xf, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= m0 + m1 + m2) return;
  const void* w;
  long long rb;
  const float* bias;
  float* y;
  int type, r, acc;
  if (row < m0) {
    w = w0; rb = rb0; type = t0; bias = b0; y = y0; acc = acc0; r = row;
  } else if (row < m0 + m1) {
    w = w1; rb = rb1; type = t1; bias = b1; y = y1; acc = acc1; r = row - m0;
  } else {
    w = w2; rb = rb2; type = t2; bias = b2; y = y2; acc = acc2; r = row - m0 - m1;
  }
  const std::uint8_t* rowp =
      reinterpret_cast<const std::uint8_t*>(w) + rb * static_cast<long long>(r);
  const float dot = RowDotAny(type, rowp, xq, xf, K, lane);
  if (lane == 0) {
    float v = dot;
    if (bias != nullptr) v += bias[r];
    if (acc != 0) v += y[r];
    y[r] = v;
  }
}

}  // namespace

void LaunchGemv3(const GemvArgs& a, const GemvArgs& b, const GemvArgs& c,
                 cudaStream_t stream) {
  if (a.M + b.M + c.M <= 0) return;
  const int blocks = (a.M + b.M + c.M + kWarpsPerBlock - 1) / kWarpsPerBlock;
  Gemv3Kernel<<<blocks, 32 * kWarpsPerBlock, 0, stream>>>(
      a.w, static_cast<long long>(RowBytes(a.type, a.K)), static_cast<int>(a.type), a.M,
      a.bias, a.y, a.accumulate ? 1 : 0, b.w, static_cast<long long>(RowBytes(b.type, b.K)),
      static_cast<int>(b.type), b.M, b.bias, b.y, b.accumulate ? 1 : 0, c.w,
      static_cast<long long>(RowBytes(c.type, c.K)), static_cast<int>(c.type), c.M, c.bias,
      c.y, c.accumulate ? 1 : 0, a.xq, a.xf, a.K);
}

void LaunchDequantRow(const void* row, GgmlType type, int K, float* out, cudaStream_t stream) {
  DequantRowKernel<<<1, 256, 0, stream>>>(reinterpret_cast<const std::uint8_t*>(row), type, K,
                                          out);
}

int RunGemvCheck() {
  const int K = 1536;
  const int M = 8;
  const GgmlType types[] = {GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q4_K,
                            GgmlType::Q6_K};
  std::mt19937 rng(12345u);
  std::uniform_int_distribution<int> byte(0, 255);

  std::vector<float> hx(static_cast<std::size_t>(K));
  std::normal_distribution<float> nrm(0.0f, 1.0f);
  for (float& v : hx) v = nrm(rng);

  float* dx = nullptr;
  float* dy = nullptr;
  block_q8_1* dxq = nullptr;
  cudaMalloc(&dx, sizeof(float) * K);
  cudaMalloc(&dy, sizeof(float) * M);
  cudaMalloc(&dxq, sizeof(block_q8_1) * (K / 32));
  cudaMemcpy(dx, hx.data(), sizeof(float) * K, cudaMemcpyHostToDevice);
  LaunchQuantize(dx, dxq, K, nullptr);
  std::vector<block_q8_1> hxq(static_cast<std::size_t>(K / 32));
  cudaMemcpy(hxq.data(), dxq, sizeof(block_q8_1) * (K / 32), cudaMemcpyDeviceToHost);

  int failures = 0;
  std::printf("[qcheck] K=%d M=%d, activation quantised to q8_1 (same on both sides)\n", K, M);
  std::printf("  %-6s %14s %14s %10s\n", "type", "reference", "kernel", "rel err");
  for (GgmlType t : types) {
    const std::size_t rb = RowBytes(t, K);
    std::vector<std::uint8_t> host(rb * M, 0);
    for (std::size_t i = 0; i < host.size(); ++i) host[i] = static_cast<std::uint8_t>(byte(rng));
    for (int m = 0; m < M; ++m) {
      std::uint8_t* row = host.data() + rb * static_cast<std::size_t>(m);
      if (t == GgmlType::Q4_K) {
        for (int b = 0; b < K / QK_K; ++b) {
          block_q4_K* p = reinterpret_cast<block_q4_K*>(row) + b;
          p->d = HostF2H(0.02f);
          p->dmin = HostF2H(0.01f);
        }
      } else if (t == GgmlType::Q6_K) {
        for (int b = 0; b < K / QK_K; ++b) {
          block_q6_K* p = reinterpret_cast<block_q6_K*>(row) + b;
          p->d = HostF2H(0.01f);
        }
      } else if (t == GgmlType::Q8_0) {
        for (int b = 0; b < K / 32; ++b) {
          block_q8_0* p = reinterpret_cast<block_q8_0*>(row) + b;
          p->d = HostF2H(0.01f);
        }
      } else if (t == GgmlType::F16) {
        std::uint16_t* p = reinterpret_cast<std::uint16_t*>(row);
        for (int i = 0; i < K; ++i) p[i] = HostF2H(nrm(rng));
      } else {
        float* p = reinterpret_cast<float*>(row);
        for (int i = 0; i < K; ++i) p[i] = nrm(rng);
      }
    }

    void* dw = nullptr;
    cudaMalloc(&dw, rb * M);
    cudaMemcpy(dw, host.data(), rb * M, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0, sizeof(float) * M);

    GemvArgs a{};
    a.w = dw;
    a.type = t;
    a.M = M;
    a.K = K;
    a.xq = dxq;
    a.xf = dx;
    a.y = dy;
    LaunchGemv(a, nullptr);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
      std::printf("  %-6s  launch failed: %s\n", GgmlTypeName(t), cudaGetErrorString(e));
      ++failures;
      cudaFree(dw);
      continue;
    }
    std::vector<float> got(static_cast<std::size_t>(M));
    cudaMemcpy(got.data(), dy, sizeof(float) * M, cudaMemcpyDeviceToHost);

    double worst = 0.0;
    double ref0 = 0.0, got0 = 0.0;
    for (int m = 0; m < M; ++m) {
      std::vector<double> w;
      HostDequant(t, host.data() + rb * static_cast<std::size_t>(m), K, &w);
      double ref = 0.0;
      for (int i = 0; i < K; ++i) {
        const block_q8_1& ab = hxq[static_cast<std::size_t>(i / 32)];
        const double xe = (t == GgmlType::F32 || t == GgmlType::F16)
                              ? static_cast<double>(hx[static_cast<std::size_t>(i)])
                              : HalfToFloat(ab.d) * static_cast<double>(ab.qs[i % 32]);
        ref += w[static_cast<std::size_t>(i)] * xe;
      }
      if (m == 0) {
        ref0 = ref;
        got0 = got[0];
      }
      const double rel = std::fabs(got[m] - ref) / (std::fabs(ref) > 1e-9 ? std::fabs(ref) : 1.0);
      if (rel > worst) worst = rel;
    }
    const bool ok = worst < 2e-5;
    if (!ok) ++failures;
    std::printf("  %-6s %14.6f %14.6f %10.2e  %s\n", GgmlTypeName(t), ref0, got0, worst,
                ok ? "ok" : "FAIL");
    cudaFree(dw);
  }
  cudaFree(dx);
  cudaFree(dy);
  cudaFree(dxq);
  std::printf("[qcheck] %s\n", failures == 0 ? "all formats agree" : "MISMATCH");
  return failures;
}

}  // namespace kp
