// SPDX-License-Identifier: Apache-2.0
#include "kp/api.cuh"
#include "kp/common.cuh"

#include <cstdio>

namespace kp {
namespace {

int Attr(int dev, cudaDeviceAttr a) {
  int v = -1;
  cudaDeviceGetAttribute(&v, a, dev);
  return v;
}

// CUDA 13 renamed cudaDevAttrMemoryBusWidth -> cudaDevAttrGlobalMemoryBusWidth
// (same enum value, 37). Keep building on CUDA 12.x too.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
constexpr cudaDeviceAttr kMemBusWidthAttr = cudaDevAttrGlobalMemoryBusWidth;
#else
constexpr cudaDeviceAttr kMemBusWidthAttr = cudaDevAttrMemoryBusWidth;
#endif

// fp32 lanes per SM, used only for the back-of-envelope ceiling.
int Fp32LanesPerSm(int major, int minor) {
  if (major == 7 && minor == 5) return 64;  // Turing sm_75
  if (major >= 8) return 128;               // Ampere / Ada / Hopper / Blackwell
  return 128;
}

}  // namespace

double EstimatedPeakBwGBs() {
  int dev = 0;
  KP_CHECK(cudaGetDevice(&dev));
  const int memKHz = Attr(dev, cudaDevAttrMemoryClockRate);
  const int busBits = Attr(dev, kMemBusWidthAttr);
  if (memKHz <= 0 || busBits <= 0) return 0.0;
  // NVIDIA reports memory clock such that 2 * clock * (bus/8) is the HBM rate.
  return 2.0 * (memKHz * 1.0e3) * (busBits / 8.0) / 1.0e9;
}

void PrintDeviceProps() {
  int dev = 0;
  KP_CHECK(cudaGetDevice(&dev));

  cudaDeviceProp prop{};
  KP_CHECK(cudaGetDeviceProperties(&prop, dev));

  const int major = Attr(dev, cudaDevAttrComputeCapabilityMajor);
  const int minor = Attr(dev, cudaDevAttrComputeCapabilityMinor);
  const int sms = Attr(dev, cudaDevAttrMultiProcessorCount);
  const int clkKHz = Attr(dev, cudaDevAttrClockRate);
  const int memKHz = Attr(dev, cudaDevAttrMemoryClockRate);
  const int busBits = Attr(dev, kMemBusWidthAttr);
  const int warp = Attr(dev, cudaDevAttrWarpSize);
  const int l2 = Attr(dev, cudaDevAttrL2CacheSize);
  const int smemSm = Attr(dev, cudaDevAttrMaxSharedMemoryPerMultiprocessor);
  const int smemBlk = Attr(dev, cudaDevAttrMaxSharedMemoryPerBlock);
  const int smemOptin = Attr(dev, cudaDevAttrMaxSharedMemoryPerBlockOptin);
  const int regsSm = Attr(dev, cudaDevAttrMaxRegistersPerMultiprocessor);
  const int thrBlk = Attr(dev, cudaDevAttrMaxThreadsPerBlock);
  const int thrSm = Attr(dev, cudaDevAttrMaxThreadsPerMultiProcessor);
  const int blkSm = Attr(dev, cudaDevAttrMaxBlocksPerMultiprocessor);
  const int asyncEng = Attr(dev, cudaDevAttrAsyncEngineCount);

  std::size_t freeB = 0;
  std::size_t totalB = 0;
  KP_CHECK(cudaMemGetInfo(&freeB, &totalB));

  const double bwEst = EstimatedPeakBwGBs();
  const double lanes = static_cast<double>(sms) * Fp32LanesPerSm(major, minor);
  const double fp32Tf = lanes * 2.0 * (clkKHz * 1.0e3) / 1.0e12;
  const double ridge = bwEst > 0.0 ? (fp32Tf * 1.0e12) / (bwEst * 1.0e9) : 0.0;

  std::printf("-- device ------------------------------------------------\n");
  std::printf("  name          %s\n", prop.name);
  std::printf("  compute       sm_%d%d (%d.%d)\n", major, minor, major, minor);
  std::printf("  SMs           %d  (max %d thr/SM, %d thr/block, %d blocks/SM)\n",
              sms, thrSm, thrBlk, blkSm);
  std::printf("  warp          %d threads\n", warp);
  std::printf("  clock         %.0f MHz\n", clkKHz / 1.0e3);
  std::printf("  memory        %.2f GiB total, %.2f GiB free\n",
              totalB / 1073741824.0, freeB / 1073741824.0);
  std::printf("  bus           %d-bit @ %.0f MHz\n", busBits, memKHz / 1.0e3);
  std::printf("  L2            %.0f KiB\n", l2 / 1024.0);
  std::printf("  smem          %d KiB/SM, %d KiB/block, %d KiB opt-in\n",
              smemSm / 1024, smemBlk / 1024, smemOptin / 1024);
  std::printf("  regs          %d /SM\n", regsSm);
  std::printf("  copy engines  %d\n", asyncEng);
  std::printf("-- analytic ceilings (ESTIMATES; `kp probe` measures them) --\n");
  std::printf("  HBM bw        %.1f GB/s   (2 * mem_clk * bus/8)\n", bwEst);
  std::printf("  fp32          %.2f TFLOP/s (%.0f lanes @ %.0f MHz)\n", fp32Tf,
              lanes, clkKHz / 1.0e3);
  std::printf("  ridge point   %.1f flop/byte\n", ridge);
  std::printf("---------------------------------------------------------\n");
}

namespace {

__global__ void SmokeCopyKernel(const float4* __restrict__ src,
                               float4* __restrict__ dst, long long n4) {
  long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (; i < n4; i += stride) dst[i] = src[i];
}

}  // namespace

double SmokeCopyBench(std::size_t bytes, int iters) {
  int dev = 0;
  KP_CHECK(cudaGetDevice(&dev));
  const int sms = Attr(dev, cudaDevAttrMultiProcessorCount);
  const double bwEst = EstimatedPeakBwGBs();

  const std::size_t n4 = bytes / sizeof(float4);
  float4* a = nullptr;
  float4* b = nullptr;
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&a), n4 * sizeof(float4)));
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&b), n4 * sizeof(float4)));
  KP_CHECK(cudaMemset(a, 0, n4 * sizeof(float4)));

  const int threads = 256;
  const int blocks = sms * 24;

  for (int i = 0; i < 5; ++i)
    SmokeCopyKernel<<<blocks, threads>>>(a, b, static_cast<long long>(n4));
  KP_CHECK(cudaDeviceSynchronize());

  GpuTimer t;
  t.Start();
  for (int i = 0; i < iters; ++i)
    SmokeCopyKernel<<<blocks, threads>>>(a, b, static_cast<long long>(n4));
  const float ms = t.StopMs();

  KP_CHECK(cudaGetLastError());
  KP_CHECK(cudaFree(a));
  KP_CHECK(cudaFree(b));

  const double gbMoved = 2.0 * static_cast<double>(bytes) * iters / 1.0e9;
  const double gbs = gbMoved / (ms / 1.0e3);

  std::printf("[smoke] streaming copy, %.1f MiB/array, %d iters\n",
              bytes / 1048576.0, iters);
  if (bwEst > 0.0)
    std::printf("[smoke] %.1f GB/s = %.1f%% of analytic %.1f GB/s\n", gbs,
                100.0 * gbs / bwEst, bwEst);
  else
    std::printf("[smoke] %.1f GB/s\n", gbs);

  return gbs;
}

}  // namespace kp
