// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace kp {

// The only ggml types the fixtures use. Anything else is rejected at load
// time rather than silently mis-dequantised.
enum class GgmlType : std::uint32_t {
  F32 = 0,
  F16 = 1,
  Q8_0 = 8,
  Q4_K = 12,
  Q6_K = 14,
  Unknown = 0xffffffffu,
};

const char* GgmlTypeName(GgmlType t);

struct GgmlTensor {
  std::string name;
  GgmlType type = GgmlType::Unknown;
  int n_dims = 0;
  long long ne[4] = {1, 1, 1, 1};
  std::size_t offset = 0;  // relative to the data section
};

struct GgufFile {
  std::vector<std::uint8_t> bytes;
  std::size_t data_offset = 0;
  std::vector<GgmlTensor> tensors;
  std::map<std::string, std::string> strs;
  std::map<std::string, double> nums;

  const GgmlTensor* Find(const std::string& name) const;
  const std::uint8_t* Data(const GgmlTensor& t) const {
    return bytes.data() + data_offset + t.offset;
  }
  std::string Str(const std::string& key, const std::string& fallback = "") const;
  double Num(const std::string& suffix, double fallback = 0.0) const;
};

// Bytes for one row of K elements in the given format.
std::size_t RowBytes(GgmlType t, long long K);

bool LoadGguf(const char* path, GgufFile* out, std::string* err);

// `kp info <model.gguf>`
int RunGgufInfo(const char* path);

}  // namespace kp
