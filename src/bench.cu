// SPDX-License-Identifier: Apache-2.0
#include "kp/bench.cuh"
#include "kp/api.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace kp {
namespace {

constexpr std::size_t kMiB = 1048576;

__global__ void FlushKernel(float4* __restrict__ p, long long n4) {
  long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (; i < n4; i += stride) p[i] = z;
}

__global__ void ReadKernel(const float4* __restrict__ src, float* __restrict__ sink,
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

__global__ void WriteKernel(float4* __restrict__ dst, long long n4) {
  long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  const float4 v = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  for (; i < n4; i += stride) dst[i] = v;
}

__global__ void BenchCopyKernel(const float4* __restrict__ src,
                               float4* __restrict__ dst, long long n4) {
  long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (; i < n4; i += stride) dst[i] = __ldg(&src[i]);
}

// Balanced load+math kernel used only to drag the SM and memory clocks up to
// their boosted state before the first measurement. 256 FMA per float4 read
// puts it at the card's ridge point (32 flop/byte), so neither the ALUs nor
// DRAM are idle.
__global__ void RampKernel(const float4* __restrict__ src, float* __restrict__ sink,
                           long long n4) {
  long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  float a0 = 1.0f, a1 = 1.0f, a2 = 1.0f, a3 = 1.0f;
  for (; i < n4; i += stride) {
    const float4 v = __ldg(&src[i]);
#pragma unroll
    for (int t = 0; t < 32; ++t) {
      a0 = a0 * v.x + v.y;
      a1 = a1 * v.z + v.w;
      a2 = a2 * v.x + v.z;
      a3 = a3 * v.w + v.y;
      a0 = a0 * v.y + v.x;
      a1 = a1 * v.w + v.z;
      a2 = a2 * v.z + v.x;
      a3 = a3 * v.y + v.w;
    }
  }
  const float s = a0 + a1 + a2 + a3;
  if (s == -1234.5f) sink[0] = s;
}

struct Row {
  const char* op;
  const char* variant;
  double mib;
  double gb_moved;
  Stats stats;
};

double Gbs(const Row& r) { return r.gb_moved / (r.stats.median / 1.0e3); }

}  // namespace

L2Flusher::L2Flusher(std::size_t bytes) {
  std::size_t b = bytes;
  if (b < 32 * kMiB) b = 32 * kMiB;
  n4_ = static_cast<long long>(b / sizeof(float4));
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&buf_), n4_ * sizeof(float4)));
}

L2Flusher::~L2Flusher() {
  if (buf_ != nullptr) cudaFree(buf_);
}

void L2Flusher::Flush(cudaStream_t s) {
  FlushKernel<<<512, 256, 0, s>>>(reinterpret_cast<float4*>(buf_), n4_);
}

void RampClocks(int millis) {
  // Why this exists: on this card an ALU-bound kernel run straight after an idle
  // period measures ~25% slower than the same kernel once the clocks have
  // boosted. The ramp is longer than any single op in the sweep, so it has to
  // happen before the first timed region, not inside it.
  const std::size_t bytes = 64 * kMiB;
  const long long n4 = static_cast<long long>(bytes / sizeof(float4));
  float4* buf = nullptr;
  float* sink = nullptr;
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&buf), bytes));
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&sink), sizeof(float)));
  KP_CHECK(cudaMemset(buf, 0, bytes));
  int sms = 0;
  KP_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));

  cudaEvent_t t0 = nullptr, t1 = nullptr;
  KP_CHECK(cudaEventCreate(&t0));
  KP_CHECK(cudaEventCreate(&t1));
  KP_CHECK(cudaEventRecord(t0, nullptr));
  int launches = 0;
  for (;;) {
    RampKernel<<<sms * 8, 256>>>(buf, sink, n4);
    ++launches;
    KP_CHECK(cudaEventRecord(t1, nullptr));
    KP_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    KP_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    if (ms >= static_cast<float>(millis) || launches > 20000) break;
  }
  KP_CHECK(cudaEventDestroy(t0));
  KP_CHECK(cudaEventDestroy(t1));
  KP_CHECK(cudaFree(buf));
  KP_CHECK(cudaFree(sink));
}

double ReadJsonNumber(const char* path, const char* key) {
  std::ifstream in(path);
  if (!in) return -1.0;
  const std::string doc((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
  const std::string k = std::string("\"") + key + "\"";
  const std::size_t p = doc.find(k);
  if (p == std::string::npos) return -1.0;
  const std::size_t colon = doc.find(':', p);
  if (colon == std::string::npos) return -1.0;
  return std::strtod(doc.c_str() + colon + 1, nullptr);
}

int RunHarnessBench(const char* csv_path) {
  int dev = 0;
  KP_CHECK(cudaGetDevice(&dev));
  int sms = 0;
  KP_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));

  const double bwEst = EstimatedPeakBwGBs();
  const double bwMeasured = ReadJsonNumber("data/roofline.json", "hbm_bw_gbs");
  const double bwRef = (bwMeasured > 0.0) ? bwMeasured : bwEst;

  const std::size_t bytes = 256 * kMiB;
  const long long n4 = static_cast<long long>(bytes / sizeof(float4));
  const int threads = 256;
  const int blocks = sms * 24;
  const int warmup = 5;
  const int reps = 30;

  float4* a = nullptr;
  float4* b = nullptr;
  float* sink = nullptr;
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&a), bytes));
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&b), bytes));
  KP_CHECK(cudaMalloc(reinterpret_cast<void**>(&sink), sizeof(float)));
  KP_CHECK(cudaMemset(a, 0, bytes));

  L2Flusher flusher(48 * kMiB);

  std::printf("[bench] harness validation: read / write / copy vs the ceiling\n");
  std::printf("[bench] %d reps, %d warmup, L2 flushed before every rep\n", reps, warmup);
  if (bwMeasured > 0.0)
    std::printf("[bench] reference = MEASURED %.1f GB/s (data/roofline.json)\n",
                bwMeasured);
  else
    std::printf("[bench] reference = analytic %.1f GB/s (run `kp probe` first)\n",
                bwEst);

  std::vector<Row> rows;

  {
    const auto ms = TimeRepeated(
        [&](cudaStream_t s) { WriteKernel<<<blocks, threads, 0, s>>>(b, n4); }, warmup,
        reps, &flusher);
    rows.push_back({"write", "grid-stride float4", bytes / static_cast<double>(kMiB),
                    bytes / 1.0e9, Summarize(ms)});
  }
  {
    const auto ms = TimeRepeated(
        [&](cudaStream_t s) { ReadKernel<<<blocks, threads, 0, s>>>(a, sink, n4); },
        warmup, reps, &flusher);
    rows.push_back({"read", "grid-stride float4", bytes / static_cast<double>(kMiB),
                    bytes / 1.0e9, Summarize(ms)});
  }
  {
    const auto ms = TimeRepeated(
        [&](cudaStream_t s) { BenchCopyKernel<<<blocks, threads, 0, s>>>(a, b, n4); },
        warmup, reps, &flusher);
    rows.push_back({"copy", "grid-stride float4", bytes / static_cast<double>(kMiB),
                    2.0 * bytes / 1.0e9, Summarize(ms)});
  }

  for (const Row& r : rows) {
    std::printf("  %-6s %-22s %7.1f MiB  med %8.3f ms  p10/90 %7.3f/%7.3f  %7.1f GB/s",
                r.op, r.variant, r.mib, r.stats.median, r.stats.p10, r.stats.p90,
                Gbs(r));
    if (bwRef > 0.0) std::printf("  %5.1f%%", 100.0 * Gbs(r) / bwRef);
    std::printf("\n");
  }

  const double copyGbs = Gbs(rows[2]);
  std::printf("[bench] copy = %.1f GB/s", copyGbs);
  if (bwRef > 0.0) std::printf(" = %.1f%% of reference", 100.0 * copyGbs / bwRef);
  std::printf("\n");

  if (csv_path != nullptr && csv_path[0] != '\0') {
    const std::filesystem::path p(csv_path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(csv_path);
    if (!out) {
      std::fprintf(stderr, "[bench] cannot write %s\n", csv_path);
    } else {
      out << "op,variant,bytes_mib,reps,median_ms,p10_ms,p90_ms,gb_s,pct_ref\n";
      for (const Row& r : rows) {
        out << r.op << ',' << r.variant << ',' << r.mib << ',' << reps << ','
            << r.stats.median << ',' << r.stats.p10 << ',' << r.stats.p90 << ','
            << Gbs(r) << ',' << (bwRef > 0.0 ? 100.0 * Gbs(r) / bwRef : 0.0) << "\n";
      }
      std::printf("[bench] wrote %s\n", csv_path);
    }
  }

  KP_CHECK(cudaFree(a));
  KP_CHECK(cudaFree(b));
  KP_CHECK(cudaFree(sink));
  return 0;
}

}  // namespace kp
