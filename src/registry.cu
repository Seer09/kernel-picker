// SPDX-License-Identifier: Apache-2.0
#include "kp/api.cuh"
#include "kp/bench.cuh"
#include "kp/ops.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace kp {
namespace {

std::vector<void*>& Allocs() {
  static std::vector<void*> a;
  return a;
}

std::vector<TimedOp> AllOps(const Dims& d) {
  std::vector<TimedOp> ops = BuildMatvecOps(d);
  std::vector<TimedOp> norm = BuildNormOps(d);
  ops.insert(ops.end(), norm.begin(), norm.end());
  std::vector<TimedOp> attn = BuildAttnOps(d);
  ops.insert(ops.end(), attn.begin(), attn.end());
  std::vector<TimedOp> qkv = BuildQkvOps(d);
  ops.insert(ops.end(), qkv.begin(), qkv.end());
  return ops;
}

std::vector<CheckRow> AllChecks() {
  std::vector<CheckRow> rows = CheckMatvec();
  std::vector<CheckRow> norm = CheckNorm();
  rows.insert(rows.end(), norm.begin(), norm.end());
  std::vector<CheckRow> attn = CheckAttn();
  rows.insert(rows.end(), attn.begin(), attn.end());
  std::vector<CheckRow> qkv = CheckQkv();
  rows.insert(rows.end(), qkv.begin(), qkv.end());
  return rows;
}

}  // namespace

void* TrackMalloc(std::size_t bytes) {
  void* p = nullptr;
  KP_CHECK(cudaMalloc(&p, bytes));
  Allocs().push_back(p);
  return p;
}

void FreeAllDeviceBuffers() {
  for (void* p : Allocs()) cudaFree(p);
  Allocs().clear();
}

int RunCheck() {
  std::printf("[check] every variant vs an fp64 reference on a small shape\n");
  std::printf("%-16s %-12s %12s %12s  %s\n", "op", "variant", "max_abs", "max_rel",
              "verdict");
  std::printf("%s\n", std::string(66, '-').c_str());
  const std::vector<CheckRow> rows = AllChecks();
  int fails = 0;
  for (const CheckRow& r : rows) {
    std::printf("%-16s %-12s %12.3e %12.3e  %s\n", r.op.c_str(), r.variant.c_str(),
                r.max_abs, r.max_rel, r.pass ? "ok" : "FAIL");
    if (!r.pass) ++fails;
  }
  FreeAllDeviceBuffers();
  std::printf("%s\n", std::string(66, '-').c_str());
  std::printf("[check] %d/%d variants agree with the reference\n",
              static_cast<int>(rows.size()) - fails, static_cast<int>(rows.size()));
  return fails;
}

int RunSweep(const char* csv_path) {
  const Dims d;
  RampClocks(600);
  const double ceiling = ReadJsonNumber("data/roofline.json", "hbm_read_gbs");
  if (ceiling <= 0.0) {
    std::printf("[sweep] run `kp probe` first: no measured ceiling available\n");
    return 2;
  }
  const std::vector<TimedOp> ops = AllOps(d);
  L2Flusher flusher(48u << 20);

  FILE* csv = std::fopen(csv_path, "w");
  if (csv == nullptr) {
    std::printf("[sweep] cannot write %s\n", csv_path);
    return 2;
  }
  std::fprintf(csv, "op,variant,shape,bytes_mib,reps,median_ms,p10_ms,p90_ms,gb_s,pct_ceiling\n");

  std::printf("[sweep] ceiling = %.1f GB/s measured; 5 warmup + 30 reps, L2 flushed\n",
              ceiling);
  std::printf("[sweep] %-16s %-12s %-12s %9s %9s %9s %7s\n", "op", "variant", "shape",
              "MiB", "ms", "GB/s", "%ceil");
  std::printf("%s\n", std::string(84, '-').c_str());

  for (const TimedOp& op : ops) {
    const std::vector<double> ms = TimeRepeated(op.launch, 5, 30, &flusher, nullptr);
    const Stats st = Summarize(ms);
    const double gb = op.bytes / 1e9;
    const double gbs = (st.median > 0.0) ? gb / (st.median / 1e3) : 0.0;
    const double pct = 100.0 * gbs / ceiling;
    std::printf("[sweep] %-16s %-12s %-12s %9.1f %9.4f %9.1f %6.1f%%\n", op.op.c_str(),
                op.variant.c_str(), op.shape.c_str(), op.bytes / (1024.0 * 1024.0),
                st.median, gbs, pct);
    std::fprintf(csv, "%s,%s,%s,%.3f,%d,%.6f,%.6f,%.6f,%.3f,%.2f\n", op.op.c_str(),
                 op.variant.c_str(), op.shape.c_str(), op.bytes / (1024.0 * 1024.0), 30,
                 st.median, st.p10, st.p90, gbs, pct);
  }
  std::fclose(csv);
  FreeAllDeviceBuffers();
  std::printf("%s\n", std::string(84, '-').c_str());
  std::printf("[sweep] wrote %s\n", csv_path);
  return 0;
}

}  // namespace kp
