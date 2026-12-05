#include "kp/ops.cuh"
#include "kp/bench.cuh"
#include "kp/q4k.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace kp {
namespace {

// =======================================================================
// matvec_q4_k : y[m] = sum_k W[m][k] * x[k],  W stored as Q4_K rows.
//
// Decode reads M*K*0.5625 bytes of weights for M*K MACs, i.e. ~0.4 TFLOP/s of
// math against a 117 GB/s ceiling: purely bandwidth bound. The variants differ
// only in how well they saturate DRAM.
// =======================================================================

__host__ inline uint16_t FloatToHalfBits(float f) {
  const __half h = __float2half(f);
  uint16_t r = 0;
  std::memcpy(&r, &h, 2);
  return r;
}

// ---- variant 0: one thread per row, scalar, no coalescing -------------
__global__ void MatvecQ4K_Scalar(const block_q4_K* __restrict__ w,
                                 const float* __restrict__ x, float* __restrict__ y,
                                 int M, int K) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int nb = K / QK_K;
  const block_q4_K* wr = w + static_cast<long long>(row) * nb;
  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const block_q4_K* blk = wr + b;
    const float d = H2F(blk->d), dmin = H2F(blk->dmin);
    for (int g = 0; g < 4; ++g) {
      uint8_t sc0, mm0, sc1, mm1;
      GetScaleMinK4(2 * g, blk->scales, &sc0, &mm0);
      GetScaleMinK4(2 * g + 1, blk->scales, &sc1, &mm1);
      const float d1 = d * sc0, m1 = dmin * mm0;
      const float d2 = d * sc1, m2 = dmin * mm1;
      const int kb = b * QK_K + g * 64;
      for (int i = 0; i < 32; ++i) {
        const int q = blk->qs[g * 32 + i];
        acc += (d1 * static_cast<float>(q & 0xF) - m1) * x[kb + i];
        acc += (d2 * static_cast<float>(q >> 4) - m2) * x[kb + 32 + i];
      }
    }
  }
  y[row] = acc;
}

// ---- variant 1: one warp per row, fp32 -------------------------------
__global__ void MatvecQ4K_WarpF32(const block_q4_K* __restrict__ w,
                                  const float* __restrict__ x, float* __restrict__ y,
                                  int M, int K) {
  const int warps = blockDim.x >> 5;
  const int row = blockIdx.x * warps + (threadIdx.x >> 5);
  if (row >= M) return;
  const int lane = threadIdx.x & 31;
  const int nb = K / QK_K;
  const block_q4_K* wr = w + static_cast<long long>(row) * nb;
  const float acc = Q4KRowDot(wr, x, nb, lane);
  if (lane == 0) y[row] = acc;
}

// ---- variant 2: one warp per row, int8 dp4a --------------------------
__global__ void MatvecQ4K_WarpDp4a(const block_q4_K* __restrict__ w,
                                   const block_q8_1* __restrict__ xq,
                                   float* __restrict__ y, int M, int K) {
  const int warps = blockDim.x >> 5;
  const int row = blockIdx.x * warps + (threadIdx.x >> 5);
  if (row >= M) return;
  const int lane = threadIdx.x & 31;
  const int nb = K / QK_K;
  const block_q4_K* wr = w + static_cast<long long>(row) * nb;
  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) acc += Q4KBlockDp4a(wr + b, xq, b, lane);
  acc = WarpSum(acc);
  if (lane == 0) y[row] = acc;
}

// ---- variant 3: four warps per row, dp4a (more parallelism at small M) -
__global__ void MatvecQ4K_BlockDp4a(const block_q4_K* __restrict__ w,
                                    const block_q8_1* __restrict__ xq,
                                    float* __restrict__ y, int M, int K) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarp = blockDim.x >> 5;
  const int nb = K / QK_K;
  const block_q4_K* wr = w + static_cast<long long>(row) * nb;
  float acc = 0.0f;
  for (int b = warp; b < nb; b += nwarp) acc += Q4KBlockDp4a(wr + b, xq, b, lane);
  acc = WarpSum(acc);
  __shared__ float red[8];
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < nwarp; ++i) t += red[i];
    y[row] = t;
  }
}

}  // namespace

void LaunchMatvecQ4K_WarpF32(const block_q4_K* w, const float* x, float* y, int M, int K,
                             cudaStream_t s) {
  MatvecQ4K_WarpF32<<<(M + 7) / 8, 256, 0, s>>>(w, x, y, M, K);
}

void MatvecQ4KReference(const block_q4_K* w, const float* x, double* y, int M, int K) {
  const int nb = K / QK_K;
  for (int m = 0; m < M; ++m) {
    double acc = 0.0;
    const block_q4_K* row = w + static_cast<long long>(m) * nb;
    for (int b = 0; b < nb; ++b) {
      const float d = HalfToFloat(row[b].d);
      const float dmin = HalfToFloat(row[b].dmin);
      for (int g = 0; g < 4; ++g) {
        uint8_t sc0, mm0, sc1, mm1;
        GetScaleMinK4(2 * g, row[b].scales, &sc0, &mm0);
        GetScaleMinK4(2 * g + 1, row[b].scales, &sc1, &mm1);
        const double d1 = static_cast<double>(d * sc0);
        const double m1 = static_cast<double>(dmin * mm0);
        const double d2 = static_cast<double>(d * sc1);
        const double m2 = static_cast<double>(dmin * mm1);
        const int kb = b * QK_K + g * 64;
        for (int i = 0; i < 32; ++i) {
          const int q = row[b].qs[g * 32 + i];
          acc += (d1 * static_cast<double>(q & 0xF) - m1) * x[kb + i];
          acc += (d2 * static_cast<double>(q >> 4) - m2) * x[kb + 32 + i];
        }
      }
    }
    y[m] = acc;
  }
}

void FillRandomQ4K(block_q4_K* h, int nblocks) {
  std::mt19937 rng(12345u);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_real_distribution<float> scale(0.002f, 0.02f);
  for (int i = 0; i < nblocks; ++i) {
    h[i].d = FloatToHalfBits(scale(rng));
    h[i].dmin = FloatToHalfBits(scale(rng));
    for (int j = 0; j < 12; ++j) h[i].scales[j] = static_cast<uint8_t>(byte(rng));
    for (int j = 0; j < 128; ++j) h[i].qs[j] = static_cast<uint8_t>(byte(rng));
  }
}

double MatvecBytes(int M, int K) {
  return static_cast<double>(M) * (K / QK_K) * sizeof(block_q4_K) +
         static_cast<double>(K) * 4.0 + static_cast<double>(M) * 4.0;
}

std::string MatvecShape(int M, int K) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%dx%d", M, K);
  return std::string(buf);
}

std::vector<TimedOp> BuildMatvecOps(const Dims& d) {
  // Real projections of the 1.5B fixture.
  std::vector<TimedOp> ops;
  struct Proj { const char* name; int M; int K; };
  const Proj projs[] = {
      {"q", d.n_heads * d.head_dim, d.hidden},
      {"k", d.n_kv * d.head_dim, d.hidden},
      {"ffn_gate", d.ffn, d.hidden},
      {"lm_head", d.vocab, d.hidden},
  };

  for (const Proj& p : projs) {
    const int M = p.M;
    const int K = p.K;
    const int nblocks = M * (K / QK_K);
    auto* w = static_cast<block_q4_K*>(TrackMalloc(sizeof(block_q4_K) * nblocks));
    auto* x = static_cast<float*>(TrackMalloc(sizeof(float) * K));
    auto* xq = static_cast<block_q8_1*>(TrackMalloc(sizeof(block_q8_1) * (K / QK8)));
    auto* y = static_cast<float*>(TrackMalloc(sizeof(float) * M));

    std::vector<block_q4_K> host(nblocks);
    FillRandomQ4K(host.data(), nblocks);
    KP_CHECK(
        cudaMemcpy(w, host.data(), sizeof(block_q4_K) * nblocks, cudaMemcpyHostToDevice));
    std::vector<float> hx(K);
    for (int i = 0; i < K; ++i) hx[i] = std::sin(0.01f * i);
    KP_CHECK(cudaMemcpy(x, hx.data(), sizeof(float) * K, cudaMemcpyHostToDevice));
    QuantizeQ8_1(x, xq, K, nullptr);

    const std::string shape = MatvecShape(M, K);
    const double bytes = MatvecBytes(M, K);
    const int warps_per_block = 8;
    const int blocks = (M + warps_per_block - 1) / warps_per_block;

    ops.push_back({"matvec_q4_k", "scalar", shape, bytes, [=](cudaStream_t s) {
                     MatvecQ4K_Scalar<<<(M + 255) / 256, 256, 0, s>>>(w, x, y, M, K);
                   }});
    ops.push_back({"matvec_q4_k", "warp_f32", shape, bytes, [=](cudaStream_t s) {
                     MatvecQ4K_WarpF32<<<blocks, 256, 0, s>>>(w, x, y, M, K);
                   }});
    ops.push_back({"matvec_q4_k", "warp_dp4a", shape, bytes, [=](cudaStream_t s) {
                     MatvecQ4K_WarpDp4a<<<blocks, 256, 0, s>>>(w, xq, y, M, K);
                   }});
    ops.push_back({"matvec_q4_k", "block_dp4a", shape, bytes, [=](cudaStream_t s) {
                     MatvecQ4K_BlockDp4a<<<M, 128, 0, s>>>(w, xq, y, M, K);
                   }});
  }
  return ops;
}

std::vector<CheckRow> CheckMatvec() {
  std::vector<CheckRow> rows;
  const int M = 64;
  const int K = 512;
  const int nblocks = M * (K / QK_K);

  std::vector<block_q4_K> host(nblocks);
  FillRandomQ4K(host.data(), nblocks);
  std::vector<float> hx(K);
  for (int i = 0; i < K; ++i) hx[i] = std::sin(0.013f * i) * 1.5f;

  std::vector<double> ref(M, 0.0);
  MatvecQ4KReference(host.data(), hx.data(), ref.data(), M, K);

  auto* w = static_cast<block_q4_K*>(TrackMalloc(sizeof(block_q4_K) * nblocks));
  auto* x = static_cast<float*>(TrackMalloc(sizeof(float) * K));
  auto* xq = static_cast<block_q8_1*>(TrackMalloc(sizeof(block_q8_1) * (K / QK8)));
  auto* y = static_cast<float*>(TrackMalloc(sizeof(float) * M));
  KP_CHECK(cudaMemcpy(w, host.data(), sizeof(block_q4_K) * nblocks, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(x, hx.data(), sizeof(float) * K, cudaMemcpyHostToDevice));
  QuantizeQ8_1(x, xq, K, nullptr);

  std::vector<float> got(M, 0.0f);
  const int blocks = (M + 7) / 8;
  struct V { const char* name; int kind; };
  const V variants[] = {{"scalar", 0}, {"warp_f32", 1}, {"warp_dp4a", 2}, {"block_dp4a", 3}};
  for (const V& v : variants) {
    switch (v.kind) {
      case 0: MatvecQ4K_Scalar<<<(M + 255) / 256, 256>>>(w, x, y, M, K); break;
      case 1: MatvecQ4K_WarpF32<<<blocks, 256>>>(w, x, y, M, K); break;
      case 2: MatvecQ4K_WarpDp4a<<<blocks, 256>>>(w, xq, y, M, K); break;
      default: MatvecQ4K_BlockDp4a<<<M, 128>>>(w, xq, y, M, K); break;
    }
    KP_CHECK(cudaDeviceSynchronize());
    KP_CHECK(cudaMemcpy(got.data(), y, sizeof(float) * M, cudaMemcpyDeviceToHost));

    CheckRow r;
    r.op = "matvec_q4_k";
    r.variant = v.name;
    double scale = 0.0;
    for (int i = 0; i < M; ++i) scale = std::max(scale, std::fabs(ref[i]));
    for (int i = 0; i < M; ++i) {
      const double diff = std::fabs(static_cast<double>(got[i]) - ref[i]);
      r.max_abs = std::max(r.max_abs, diff);
      if (scale > 0.0) r.max_rel = std::max(r.max_rel, diff / scale);
    }
    // fp32 accumulation order differs; the int8 paths additionally carry
    // activation quantization error of ~1/127 of full scale.
    const double tol = (v.kind >= 2) ? 3e-2 : 1e-3;
    r.pass = (r.max_rel < tol);
    rows.push_back(r);
  }
  return rows;
}

}  // namespace kp
