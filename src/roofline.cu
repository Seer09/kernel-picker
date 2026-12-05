// SPDX-License-Identifier: Apache-2.0
#include "kp/api.cuh"
#include "kp/bench.cuh"
#include "kp/common.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace kp {
namespace {

constexpr std::size_t kMiB = 1048576;

// ---------------------------------------------------------------- HBM
__global__ void RlReadKernel(const float4* __restrict__ src, float* __restrict__ sink,
                            long long n4) {
  long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  float acc = 0.0f;
  for (; i < n4; i += stride) {
    const float4 v = __ldg(&src[i]);
    acc += v.x + v.y + v.z + v.w;
  }
  if (acc == -1234.5f) sink[0] = acc;
}

__global__ void RlCopyKernel(const float4* __restrict__ src, float4* __restrict__ dst,
                            long long n4) {
  long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (; i < n4; i += stride) dst[i] = __ldg(&src[i]);
}

// ------------------------------------------------------------- shared mem
__global__ void RlSmemKernel(float* __restrict__ sink, int iters) {
  extern __shared__ float sh[];
  const int n = 4096;
  for (int i = threadIdx.x; i < n; i += blockDim.x) sh[i] = static_cast<float>(i);
  __syncthreads();
  float acc = 0.0f;
  int idx = threadIdx.x;
  for (int it = 0; it < iters; ++it) {
    acc += sh[idx];
    idx = (idx + blockDim.x) & (n - 1);
    sh[idx] = acc;
  }
  if (acc == -1234.5f) sink[0] = acc;
}

// ------------------------------------------------------------- fp32 FMA
__global__ void RlFmaKernel(float* __restrict__ sink, int iters) {
  float a0 = 1.0f, a1 = 1.1f, a2 = 1.2f, a3 = 1.3f;
  float a4 = 1.4f, a5 = 1.5f, a6 = 1.6f, a7 = 1.7f;
  const float b = 1.0000001f;
  const float c = 1.0e-7f;
  for (int i = 0; i < iters; ++i) {
    a0 = fmaf(a0, b, c);
    a1 = fmaf(a1, b, c);
    a2 = fmaf(a2, b, c);
    a3 = fmaf(a3, b, c);
    a4 = fmaf(a4, b, c);
    a5 = fmaf(a5, b, c);
    a6 = fmaf(a6, b, c);
    a7 = fmaf(a7, b, c);
  }
  const float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (s == -1234.5f) sink[0] = s;
}

// ------------------------------------- packed fp16 FMA (CUDA cores, no tensor)
// Distinguishes a real tensor pipe from an emulated mma.sync: GTX 16-series
// (TU116/TU117) is sm_75 but ships WITHOUT tensor cores.
__global__ void RlHfma2Kernel(float* __restrict__ sink, int iters) {
  const __half2 b = __float2half2_rn(0.9999f);
  const __half2 c = __float2half2_rn(0.0001f);
  // Distinct seeds per chain: identical seeds let the compiler value-number
  // all 8 chains together and delete 7 of them, inflating the result.
  __half2 a0 = __float2half2_rn(1.0f);
  __half2 a1 = __float2half2_rn(1.0001f);
  __half2 a2 = __float2half2_rn(1.0002f);
  __half2 a3 = __float2half2_rn(1.0003f);
  __half2 a4 = __float2half2_rn(1.0004f);
  __half2 a5 = __float2half2_rn(1.0005f);
  __half2 a6 = __float2half2_rn(1.0006f);
  __half2 a7 = __float2half2_rn(1.0007f);
  for (int i = 0; i < iters; ++i) {
    a0 = __hfma2(a0, b, c);
    a1 = __hfma2(a1, b, c);
    a2 = __hfma2(a2, b, c);
    a3 = __hfma2(a3, b, c);
    a4 = __hfma2(a4, b, c);
    a5 = __hfma2(a5, b, c);
    a6 = __hfma2(a6, b, c);
    a7 = __hfma2(a7, b, c);
  }
  // Every accumulator must reach the output: leaving some unread lets the
  // compiler delete those chains and silently inflate the result.
  const float s = __low2float(a0) + __high2float(a0) + __low2float(a1) +
                  __high2float(a1) + __low2float(a2) + __high2float(a2) +
                  __low2float(a3) + __high2float(a3) + __low2float(a4) +
                  __high2float(a4) + __low2float(a5) + __high2float(a5) +
                  __low2float(a6) + __high2float(a6) + __low2float(a7) +
                  __high2float(a7);
  if (s == -1234.5f) sink[0] = s;
}

// ------------------------------------------------- fp16 tensor core mma
__global__ void RlHmmaKernel(float* __restrict__ sink, int iters) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  // 8 INDEPENDENT accumulator sets. A single dependent mma chain measures
  // instruction latency, not the tensor pipe: that mistake reports ~0.7 TFLOP/s
  // on this card, 5x below plain fp32 CUDA cores.
  unsigned a0 = 0x3c003c00u;
  unsigned a1 = 0x3c003c00u;
  unsigned b0 = 0x3c003c00u;
  float c[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    c[j][0] = 0.0f;
    c[j][1] = 0.0f;
    c[j][2] = 0.0f;
    c[j][3] = 0.0f;
  }
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      asm volatile(
          "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
          : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
          : "r"(a0), "r"(a1), "r"(b0));
    }
  }
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
  if (s == -1234.5f) sink[0] = s;
#else
  if (iters == -1) sink[0] = 0.0f;
#endif
}

// ----------------------------------------------------------- dp4a (int8)
__global__ void RlDp4aKernel(float* __restrict__ sink, int iters) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int a = 0x01010101;
  int b = 0x02020202;
  int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int i = 0; i < iters; ++i) {
    c0 = __dp4a(a, b, c0);
    c1 = __dp4a(a, b, c1);
    c2 = __dp4a(a, b, c2);
    c3 = __dp4a(a, b, c3);
  }
  const int s = c0 + c1 + c2 + c3;
  if (s == -12345) sink[0] = static_cast<float>(s);
#else
  if (iters == -1) sink[0] = 0.0f;
#endif
}

}  // namespace

int RunRooflineProbe(const char* json_path) {
  int dev = 0;
  KP_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  KP_CHECK(cudaGetDeviceProperties(&prop, dev));

  int sms = 0, major = 0, minor = 0, clkKHz = 0;
  KP_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  KP_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  KP_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  KP_CHECK(cudaDeviceGetAttribute(&clkKHz, cudaDevAttrClockRate, dev));

  const int threads = 256;
  const int blocks = sms * 6;
  const int warps = blocks * threads / 32;
  const int warmup = 3;
  const int reps = 15;

  const std::size_t bytes = 256 * kMiB;
  const long long n4 = static_cast<long long>(bytes / sizeof(float4));

  float4* a = nullptr;
  float4* b = nullptr;
  float* sink = nullptr;
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&a), bytes));
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&b), bytes));
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&sink), sizeof(float)));
  KP_CHECK(cudaMemset(a, 0, bytes));

  L2Flusher flusher(48 * kMiB);

  double bwRead = 0.0;
  double bwCopy = 0.0;
  {
    const auto ms = TimeRepeated(
        [&](cudaStream_t s) { RlReadKernel<<<blocks, threads, 0, s>>>(a, sink, n4); },
        warmup, reps, &flusher);
    bwRead = (bytes / 1.0e9) / (Summarize(ms).median / 1.0e3);
  }
  {
    const auto ms = TimeRepeated(
        [&](cudaStream_t s) { RlCopyKernel<<<blocks, threads, 0, s>>>(a, b, n4); },
        warmup, reps, &flusher);
    bwCopy = (2.0 * bytes / 1.0e9) / (Summarize(ms).median / 1.0e3);
  }
  const double hbm = std::max(bwRead, bwCopy);

  const int smemIters = 50000;
  const int smemBytes = 4096 * static_cast<int>(sizeof(float));
  double smemBw = 0.0;
  {
    const auto ms = TimeRepeated(
        [&](cudaStream_t s) {
          RlSmemKernel<<<blocks, threads, smemBytes, s>>>(sink, smemIters);
        },
        warmup, reps, nullptr);
    const double moved = static_cast<double>(smemIters) * threads * 8.0 * blocks;
    smemBw = moved / (Summarize(ms).median / 1.0e3) / 1.0e9;
  }

  const int fmaIters = 50000;
  double fp32Tf = 0.0;
  {
    const auto ms = TimeRepeated(
        [&](cudaStream_t s) { RlFmaKernel<<<blocks, threads, 0, s>>>(sink, fmaIters); },
        warmup, reps, nullptr);
    const double flops = static_cast<double>(fmaIters) * 8.0 * 2.0 * blocks * threads;
    fp32Tf = flops / (Summarize(ms).median / 1.0e3) / 1.0e12;
  }

  const int hfma2Iters = 50000;
  double f16CoreTf = 0.0;
  {
    const auto ms = TimeRepeated(
        [&](cudaStream_t s) { RlHfma2Kernel<<<blocks, threads, 0, s>>>(sink, hfma2Iters); },
        warmup, reps, nullptr);
    // 8 half2 FMA per iteration = 8 * 2 lanes * 2 flops
    const double flops = static_cast<double>(hfma2Iters) * 32.0 * blocks * threads;
    f16CoreTf = flops / (Summarize(ms).median / 1.0e3) / 1.0e12;
  }

  const int hmmaIters = 8000;  // 8 independent mma per iteration
  double f16Tf = 0.0;
  {
    const auto ms = TimeRepeated(
        [&](cudaStream_t s) { RlHmmaKernel<<<blocks, threads, 0, s>>>(sink, hmmaIters); },
        warmup, reps, nullptr);
    const double flops = static_cast<double>(hmmaIters) * 8.0 * warps * 2048.0;
    f16Tf = flops / (Summarize(ms).median / 1.0e3) / 1.0e12;
  }

  const int dp4aIters = 200000;
  double dp4aGops = 0.0;
  {
    const auto ms = TimeRepeated(
        [&](cudaStream_t s) { RlDp4aKernel<<<blocks, threads, 0, s>>>(sink, dp4aIters); },
        warmup, reps, nullptr);
    const double instrs = static_cast<double>(dp4aIters) * 4.0 * blocks * threads;
    dp4aGops = instrs / (Summarize(ms).median / 1.0e3) / 1.0e9;
  }

  const double bwEst = EstimatedPeakBwGBs();
  const double lanes =
      static_cast<double>(sms) * ((major == 7 && minor == 5) ? 64.0 : 128.0);
  const double fp32EstTf = lanes * 2.0 * (clkKHz * 1.0e3) / 1.0e12;

  std::printf("[probe] %s  sm_%d%d, %d SMs, %d blocks x %d thr\n", prop.name, major,
              minor, sms, blocks, threads);
  std::printf("-- measured ceilings --------------------------------------\n");
  std::printf("  %-18s %10.1f %-10s %6s   %s\n", "HBM read", bwRead, "GB/s",
              bwEst > 0 ? "" : "", "streaming read");
  std::printf("  %-18s %10.1f %-10s %5.1f%%   %s\n", "HBM copy", bwCopy, "GB/s",
              bwEst > 0 ? 100.0 * bwCopy / bwEst : 0.0, "read+write");
  std::printf("  %-18s %10.1f %-10s %6s   %s\n", "shared mem", smemBw, "GB/s", "",
              "ld/st shared, conflict-free");
  std::printf("  %-18s %10.2f %-10s %5.1f%%   %s\n", "fp32 FMA", fp32Tf, "TFLOP/s",
              fp32EstTf > 0 ? 100.0 * fp32Tf / fp32EstTf : 0.0, "8-way ILP, reg only");
  std::printf("  %-18s %10.2f %-10s %6s   %s\n", "fp16 hfma2 (cores)", f16CoreTf,
              "TFLOP/s", "", "packed fp16 on CUDA cores");
  std::printf("  %-18s %10.2f %-10s %6s   %s\n", "fp16 mma m16n8k8", f16Tf,
              "TFLOP/s", "", "mma.sync path");
  std::printf("  %-18s %10.1f %-10s %6s   %s\n", "dp4a int8", dp4aGops,
              "Gdp4a/s", "", "4 int8 MAC per instruction");
  std::printf("-----------------------------------------------------------\n");
  std::printf("  %.1f int8 TOPS via dp4a   |   ridge (fp32) %.1f flop/byte\n",
              dp4aGops * 8.0 / 1000.0,
              hbm > 0.0 ? fp32Tf * 1.0e12 / (hbm * 1.0e9) : 0.0);
  const double mmaVsCore = (f16CoreTf > 0.0) ? f16Tf / f16CoreTf : 0.0;
  std::printf("  fp16 mma / packed fp16 = %.2fx -> %s\n", mmaVsCore,
              mmaVsCore >= 1.5 ? "real tensor pipe in use"
                               : "NO usable tensor pipe (mma.sync is emulated)");

  if (json_path != nullptr && json_path[0] != '\0') {
    const std::filesystem::path p(json_path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(json_path);
    if (!out) {
      std::fprintf(stderr, "[probe] cannot write %s\n", json_path);
    } else {
      out << "{\n";
      out << "  \"device\": \"" << prop.name << "\",\n";
      out << "  \"sm\": \"" << major << '.' << minor << "\",\n";
      out << "  \"sms\": " << sms << ",\n";
      out << "  \"hbm_bw_gbs\": " << hbm << ",\n";
      out << "  \"hbm_read_gbs\": " << bwRead << ",\n";
      out << "  \"hbm_copy_gbs\": " << bwCopy << ",\n";
      out << "  \"smem_bw_gbs\": " << smemBw << ",\n";
      out << "  \"fp32_tflops\": " << fp32Tf << ",\n";
      out << "  \"fp16_tensor_tflops\": " << f16Tf << ",\n";
      out << "  \"fp16_hfma2_tflops\": " << f16CoreTf << ",\n";
      out << "  \"tensor_pipe_usable\": " << ((f16CoreTf > 0.0 && f16Tf / f16CoreTf >= 1.5) ? "true" : "false") << ",\n";
      out << "  \"dp4a_gops\": " << dp4aGops << ",\n";
      out << "  \"int8_tops\": " << (dp4aGops * 8.0 / 1000.0) << ",\n";
      out << "  \"analytic_hbm_gbs\": " << bwEst << ",\n";
      out << "  \"analytic_fp32_tflops\": " << fp32EstTf << "\n";
      out << "}\n";
      std::printf("[probe] wrote %s\n", json_path);
    }
  }

  KP_CHECK(cudaFree(a));
  KP_CHECK(cudaFree(b));
  KP_CHECK(cudaFree(sink));
  return 0;
}

}  // namespace kp
