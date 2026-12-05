#include "kp/ops.cuh"
#include "kp/bench.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace kp {
namespace {

__device__ __forceinline__ uint16_t F2H(float f) {
  __half h = __float2half(f);
  uint16_t r;
  std::memcpy(&r, &h, 2);
  return r;
}

// ---- activation quantization to q8_1 --------------------------------
__global__ void QuantizeQ8_1Kernel(const float* __restrict__ x,
                                   block_q8_1* __restrict__ out, int nblk) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblk) return;
  const float* xb = x + b * QK8;
  float amax = 0.0f;
  for (int i = 0; i < QK8; ++i) amax = fmaxf(amax, fabsf(xb[i]));
  const float d = amax / 127.0f;
  const float inv = (d > 0.0f) ? 1.0f / d : 0.0f;
  int sum = 0;
  for (int i = 0; i < QK8; ++i) {
    int q = (d > 0.0f) ? static_cast<int>(lrintf(xb[i] * inv)) : 0;
    q = max(-127, min(127, q));
    out[b].qs[i] = static_cast<int8_t>(q);
    sum += q;
  }
  out[b].d = F2H(d);
  out[b].s = F2H(d * static_cast<float>(sum));
}

// =======================================================================
// rmsnorm_q8_1 : y = x / rms(x) * w, immediately quantized to q8_1.
// Fusing the norm with the quantize that the next matmul needs removes an
// fp32 round trip per layer.
// =======================================================================

__device__ __forceinline__ float BlockSum(float v, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = v;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) shared[tid] += shared[tid + s];
    __syncthreads();
  }
  const float r = shared[0];
  __syncthreads();
  return r;
}

__device__ __forceinline__ void QuantizeBlock(const float* __restrict__ x,
                                              const float* __restrict__ w, float rms,
                                              block_q8_1* out, int b, int lane) {
  const int base = b * QK8 + lane;
  const float y = x[base] * rms * w[base];
  float amax = fabsf(y);
  int sq = 0;
  float q = 0.0f;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float d = amax / 127.0f;
  q = (d > 0.0f) ? rintf(y / d) : 0.0f;
  q = fminf(127.0f, fmaxf(-127.0f, q));
  const int qi = static_cast<int>(q);
  int s = qi;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  out[b].qs[lane] = static_cast<int8_t>(qi);
  if (lane == 0) {
    out[b].d = F2H(d);
    out[b].s = F2H(d * static_cast<float>(s));
  }
}

// ---- variant 0: two passes, scalar loads, block reduction ------------
__global__ void RmsNormQ8_1_TwoPass(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    block_q8_1* __restrict__ out, int K, float eps) {
  __shared__ float shared[256];
  float ss = 0.0f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) ss += x[i] * x[i];
  const float total = BlockSum(ss, shared);
  const float rms = rsqrtf(total / static_cast<float>(K) + eps);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarp = blockDim.x >> 5;
  const int nblk = K / QK8;
  for (int b = warp; b < nblk; b += nwarp) QuantizeBlock(x, w, rms, out, b, lane);
}

// ---- variant 1: float4 loads ----------------------------------------
__global__ void RmsNormQ8_1_Vec4(const float* __restrict__ x,
                                 const float* __restrict__ w,
                                 block_q8_1* __restrict__ out, int K, float eps) {
  __shared__ float shared[256];
  const int n4 = K / 4;
  float ss = 0.0f;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int i = threadIdx.x; i < n4; i += blockDim.x) {
    const float4 v = x4[i];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  const float total = BlockSum(ss, shared);
  const float rms = rsqrtf(total / static_cast<float>(K) + eps);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarp = blockDim.x >> 5;
  const int nblk = K / QK8;
  for (int b = warp; b < nblk; b += nwarp) QuantizeBlock(x, w, rms, out, b, lane);
}

void RmsNormQ8_1Reference(const float* x, const float* w, double* y, int K, float eps) {
  double ss = 0.0;
  for (int i = 0; i < K; ++i) ss += static_cast<double>(x[i]) * x[i];
  const double rms = std::sqrt(ss / static_cast<double>(K) + eps);
  for (int i = 0; i < K; ++i) y[i] = static_cast<double>(x[i]) * w[i] / rms;
}

double NormBytes(int K) {
  return static_cast<double>(K) * 4.0 * 2.0 +
         static_cast<double>(K / QK8) * sizeof(block_q8_1);
}

}  // namespace

void QuantizeQ8_1(const float* x, block_q8_1* out, int k, cudaStream_t s) {
  const int nblk = k / QK8;
  QuantizeQ8_1Kernel<<<(nblk + 127) / 128, 128, 0, s>>>(x, out, nblk);
}

std::vector<TimedOp> BuildNormOps(const Dims& d) {
  std::vector<TimedOp> ops;
  const int K = d.hidden;
  auto* x = static_cast<float*>(TrackMalloc(sizeof(float) * K));
  auto* w = static_cast<float*>(TrackMalloc(sizeof(float) * K));
  auto* out = static_cast<block_q8_1*>(TrackMalloc(sizeof(block_q8_1) * (K / QK8)));
  std::vector<float> hx(K), hw(K);
  for (int i = 0; i < K; ++i) {
    hx[i] = std::sin(0.017f * i) * 2.0f;
    hw[i] = 1.0f + 0.1f * std::cos(0.011f * i);
  }
  KP_CHECK(cudaMemcpy(x, hx.data(), sizeof(float) * K, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(w, hw.data(), sizeof(float) * K, cudaMemcpyHostToDevice));

  char shape[64];
  std::snprintf(shape, sizeof(shape), "1x%d", K);
  const double bytes = NormBytes(K);
  const float eps = 1e-6f;

  ops.push_back({"rmsnorm_q8_1", "two_pass", shape, bytes, [=](cudaStream_t s) {
                   RmsNormQ8_1_TwoPass<<<1, 256, 0, s>>>(x, w, out, K, eps);
                 }});
  ops.push_back({"rmsnorm_q8_1", "vec4", shape, bytes, [=](cudaStream_t s) {
                   RmsNormQ8_1_Vec4<<<1, 256, 0, s>>>(x, w, out, K, eps);
                 }});
  return ops;
}

std::vector<CheckRow> CheckNorm() {
  std::vector<CheckRow> rows;
  const int K = 512;
  const float eps = 1e-6f;
  std::vector<float> hx(K), hw(K);
  for (int i = 0; i < K; ++i) {
    hx[i] = std::sin(0.021f * i) * 1.7f;
    hw[i] = 1.0f + 0.2f * std::cos(0.013f * i);
  }
  std::vector<double> ref(K, 0.0);
  RmsNormQ8_1Reference(hx.data(), hw.data(), ref.data(), K, eps);

  auto* x = static_cast<float*>(TrackMalloc(sizeof(float) * K));
  auto* w = static_cast<float*>(TrackMalloc(sizeof(float) * K));
  auto* out = static_cast<block_q8_1*>(TrackMalloc(sizeof(block_q8_1) * (K / QK8)));
  KP_CHECK(cudaMemcpy(x, hx.data(), sizeof(float) * K, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(w, hw.data(), sizeof(float) * K, cudaMemcpyHostToDevice));

  std::vector<block_q8_1> host(K / QK8);
  const char* names[] = {"two_pass", "vec4"};
  for (int v = 0; v < 2; ++v) {
    if (v == 0)
      RmsNormQ8_1_TwoPass<<<1, 256>>>(x, w, out, K, eps);
    else
      RmsNormQ8_1_Vec4<<<1, 256>>>(x, w, out, K, eps);
    KP_CHECK(cudaDeviceSynchronize());
    KP_CHECK(cudaMemcpy(host.data(), out, sizeof(block_q8_1) * (K / QK8),
                        cudaMemcpyDeviceToHost));

    CheckRow r;
    r.op = "rmsnorm_q8_1";
    r.variant = names[v];
    double scale = 0.0;
    for (int i = 0; i < K; ++i) scale = std::max(scale, std::fabs(ref[i]));
    for (int b = 0; b < K / QK8; ++b) {
      const double d = static_cast<double>(HalfToFloat(host[b].d));
      for (int i = 0; i < QK8; ++i) {
        const double got = d * static_cast<double>(host[b].qs[i]);
        const double diff = std::fabs(got - ref[b * QK8 + i]);
        r.max_abs = std::max(r.max_abs, diff);
        if (scale > 0.0) r.max_rel = std::max(r.max_rel, diff / scale);
      }
    }
    r.pass = (r.max_rel < 2e-2);  // int8 quantization is ~1/127 of full scale
    rows.push_back(r);
  }
  return rows;
}

}  // namespace kp
