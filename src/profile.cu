// SPDX-License-Identifier: Apache-2.0
#include "kp/api.cuh"
#include "kp/bench.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace kp {
namespace {

struct Row {
  std::string op;
  std::string variant;
  std::string shape;
  double median_ms = 0.0;
  double pct = 0.0;
};

std::vector<std::string> Split(const std::string& line, char sep) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : line) {
    if (c == sep) {
      out.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  out.push_back(cur);
  return out;
}

std::vector<Row> ReadSweep(const char* path) {
  std::vector<Row> rows;
  FILE* f = std::fopen(path, "r");
  if (f == nullptr) return rows;
  char buf[1024];
  bool header = true;
  while (std::fgets(buf, sizeof(buf), f) != nullptr) {
    std::string line(buf);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    if (line.empty()) continue;
    if (header) {
      header = false;
      continue;
    }
    const std::vector<std::string> c = Split(line, ',');
    if (c.size() < 10) continue;
    Row r;
    r.op = c[0];
    r.variant = c[1];
    r.shape = c[2];
    r.median_ms = std::atof(c[5].c_str());
    r.pct = std::atof(c[9].c_str());
    rows.push_back(r);
  }
  std::fclose(f);
  return rows;
}

std::string ArchTag() {
  int major = 0, minor = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "sm_%d%d", major, minor);
  return std::string(buf);
}

}  // namespace

int RunPick(const char* csv_path, const char* out_path) {
  const std::vector<Row> rows = ReadSweep(csv_path);
  if (rows.empty()) {
    std::printf("[pick] no rows in %s: run `kp sweep` first\n", csv_path);
    return 2;
  }

  // Fastest variant per (op, shape), plus per-op tallies for the fallback.
  std::map<std::string, Row> best;
  std::map<std::string, std::map<std::string, int>> wins;
  std::map<std::string, double> worst;
  for (const Row& r : rows) {
    const std::string key = r.op + "|" + r.shape;
    auto it = best.find(key);
    if (it == best.end() || r.median_ms < it->second.median_ms) best[key] = r;
    auto w = worst.find(key);
    if (w == worst.end() || r.median_ms > w->second) worst[key] = r.median_ms;
  }
  for (const auto& kv : best) wins[kv.second.op][kv.second.variant] += 1;

  std::printf("[pick] from %s (%zu measurements)\n", csv_path, rows.size());
  std::printf("%-14s %-18s %-12s %10s %8s %8s\n", "op", "shape", "fastest", "ms",
              "%ceil", "vs slow");
  std::printf("%s\n", std::string(76, '-').c_str());
  for (const auto& kv : best) {
    const Row& r = kv.second;
    const double slow = worst[kv.first];
    const double gain = (r.median_ms > 0.0) ? slow / r.median_ms : 0.0;
    std::printf("%-14s %-18s %-12s %10.4f %7.1f%% %7.2fx\n", r.op.c_str(), r.shape.c_str(),
                r.variant.c_str(), r.median_ms, r.pct, gain);
  }

  const std::filesystem::path outp(out_path);
  if (outp.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(outp.parent_path(), ec);
  }
  FILE* f = std::fopen(out_path, "w");
  if (f == nullptr) {
    std::printf("[pick] cannot write %s\n", out_path);
    return 2;
  }
  char name[256] = {0};
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) std::snprintf(name, sizeof(name), "%s", prop.name);
  std::fprintf(f, "{\n  \"device\": \"%s\",\n  \"arch\": \"%s\",\n", name,
               ArchTag().c_str());
  std::fprintf(f, "  \"source\": \"%s\",\n  \"picks\": [\n", csv_path);
  bool first = true;
  for (const auto& kv : best) {
    const Row& r = kv.second;
    std::fprintf(f,
                 "%s    {\"op\": \"%s\", \"shape\": \"%s\", \"variant\": \"%s\", "
                 "\"median_ms\": %.4f, \"pct_ceiling\": %.2f}",
                 first ? "" : ",\n", r.op.c_str(), r.shape.c_str(), r.variant.c_str(),
                 r.median_ms, r.pct);
    first = false;
  }
  std::fprintf(f, "\n  ],\n  \"fallback\": [\n");
  // When a shape has never been swept, use the variant that wins most often for
  // that op; if the op is unknown the caller keeps its conservative default.
  first = true;
  std::printf("\n[pick] fallback per op (shape not in the sweep):\n");
  for (const auto& kv : wins) {
    std::string bestv;
    int bestn = -1;
    for (const auto& v : kv.second) {
      if (v.second > bestn) {
        bestn = v.second;
        bestv = v.first;
      }
    }
    std::printf("  %-14s -> %s\n", kv.first.c_str(), bestv.c_str());
    std::fprintf(f, "%s    {\"op\": \"%s\", \"variant\": \"%s\"}", first ? "" : ",\n",
                 kv.first.c_str(), bestv.c_str());
    first = false;
  }
  std::fprintf(f, "\n  ]\n}\n");
  std::fclose(f);
  std::printf("\n[pick] wrote %s\n", out_path);
  return 0;
}

}  // namespace kp
