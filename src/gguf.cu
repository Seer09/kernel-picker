// SPDX-License-Identifier: Apache-2.0
#include "kp/gguf.cuh"

#include "kp/quant.cuh"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace kp {
namespace {

constexpr std::uint32_t kGgufMagic = 0x46554747u;  // 'GGUF'

struct Rd {
  const std::uint8_t* p = nullptr;
  std::size_t n = 0;
  std::size_t o = 0;
  bool ok = true;

  template <typename T>
  T Get() {
    T v{};
    if (!ok || o + sizeof(T) > n) {
      ok = false;
      return v;
    }
    std::memcpy(&v, p + o, sizeof(T));
    o += sizeof(T);
    return v;
  }
  std::string Str() {
    const std::uint64_t len = Get<std::uint64_t>();
    if (!ok || len > n || o + len > n) {
      ok = false;
      return std::string();
    }
    std::string s(reinterpret_cast<const char*>(p + o), static_cast<std::size_t>(len));
    o += static_cast<std::size_t>(len);
    return s;
  }
  void Skip(std::size_t k) {
    if (!ok || o + k > n) {
      ok = false;
      return;
    }
    o += k;
  }
};

// GGUF metadata value types.
enum : std::uint32_t {
  kU8 = 0, kI8 = 1, kU16 = 2, kI16 = 3, kU32 = 4, kI32 = 5,
  kF32 = 6, kBool = 7, kString = 8, kArray = 9, kU64 = 10, kI64 = 11, kF64 = 12,
};

std::size_t ScalarSize(std::uint32_t t) {
  switch (t) {
    case kU8: case kI8: case kBool: return 1;
    case kU16: case kI16: return 2;
    case kU32: case kI32: case kF32: return 4;
    case kU64: case kI64: case kF64: return 8;
    default: return 0;
  }
}

GgmlType ToGgml(std::uint32_t t) {
  switch (t) {
    case 0: return GgmlType::F32;
    case 1: return GgmlType::F16;
    case 8: return GgmlType::Q8_0;
    case 12: return GgmlType::Q4_K;
    case 14: return GgmlType::Q6_K;
    default: return GgmlType::Unknown;
  }
}

}  // namespace

const char* GgmlTypeName(GgmlType t) {
  switch (t) {
    case GgmlType::F32: return "F32";
    case GgmlType::F16: return "F16";
    case GgmlType::Q8_0: return "Q8_0";
    case GgmlType::Q4_K: return "Q4_K";
    case GgmlType::Q6_K: return "Q6_K";
    default: return "unsupported";
  }
}

std::size_t RowBytes(GgmlType t, long long K) {
  switch (t) {
    case GgmlType::F32: return static_cast<std::size_t>(K) * 4;
    case GgmlType::F16: return static_cast<std::size_t>(K) * 2;
    case GgmlType::Q8_0: return static_cast<std::size_t>(K / 32) * 34;
    case GgmlType::Q4_K: return static_cast<std::size_t>(K / QK_K) * 144;
    case GgmlType::Q6_K: return static_cast<std::size_t>(K / QK_K) * 210;
    default: return 0;
  }
}

const GgmlTensor* GgufFile::Find(const std::string& name) const {
  for (const GgmlTensor& t : tensors) {
    if (t.name == name) return &t;
  }
  return nullptr;
}

std::string GgufFile::Str(const std::string& key, const std::string& fallback) const {
  auto it = strs.find(key);
  return it == strs.end() ? fallback : it->second;
}

// Looks up "<arch>.<suffix>", so callers can stay architecture-agnostic.
double GgufFile::Num(const std::string& suffix, double fallback) const {
  const std::string arch = Str("general.architecture");
  auto it = nums.find(arch + "." + suffix);
  if (it != nums.end()) return it->second;
  it = nums.find(suffix);
  return it == nums.end() ? fallback : it->second;
}

bool LoadGguf(const char* path, GgufFile* out, std::string* err) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    if (err) *err = std::string("cannot open ") + path;
    return false;
  }
  const std::streamoff size = f.tellg();
  f.seekg(0);
  out->bytes.resize(static_cast<std::size_t>(size));
  if (!f.read(reinterpret_cast<char*>(out->bytes.data()), size)) {
    if (err) *err = "short read";
    return false;
  }
  f.close();

  Rd rd{out->bytes.data(), out->bytes.size(), 0, true};
  const std::uint32_t magic = rd.Get<std::uint32_t>();
  if (!rd.ok || magic != kGgufMagic) {
    if (err) *err = "not a GGUF file";
    return false;
  }
  const std::uint32_t version = rd.Get<std::uint32_t>();
  if (version < 2 || version > 3) {
    if (err) *err = "unsupported GGUF version";
    return false;
  }
  const std::uint64_t n_tensors = rd.Get<std::uint64_t>();
  const std::uint64_t n_kv = rd.Get<std::uint64_t>();
  if (!rd.ok) {
    if (err) *err = "truncated header";
    return false;
  }

  for (std::uint64_t i = 0; i < n_kv && rd.ok; ++i) {
    const std::string key = rd.Str();
    const std::uint32_t type = rd.Get<std::uint32_t>();
    switch (type) {
      case kString: out->strs[key] = rd.Str(); break;
      case kArray: {
        const std::uint32_t et = rd.Get<std::uint32_t>();
        const std::uint64_t cnt = rd.Get<std::uint64_t>();
        if (et == kString) {
          for (std::uint64_t k = 0; k < cnt && rd.ok; ++k) rd.Str();
        } else if (et == kArray) {
          rd.ok = false;  // never seen in practice; refuse rather than guess
        } else {
          rd.Skip(static_cast<std::size_t>(cnt) * ScalarSize(et));
        }
        break;
      }
      case kU8: out->nums[key] = static_cast<double>(rd.Get<std::uint8_t>()); break;
      case kI8: out->nums[key] = static_cast<double>(rd.Get<std::int8_t>()); break;
      case kU16: out->nums[key] = static_cast<double>(rd.Get<std::uint16_t>()); break;
      case kI16: out->nums[key] = static_cast<double>(rd.Get<std::int16_t>()); break;
      case kU32: out->nums[key] = static_cast<double>(rd.Get<std::uint32_t>()); break;
      case kI32: out->nums[key] = static_cast<double>(rd.Get<std::int32_t>()); break;
      case kF32: out->nums[key] = static_cast<double>(rd.Get<float>()); break;
      case kBool: out->nums[key] = rd.Get<std::uint8_t>() ? 1.0 : 0.0; break;
      case kU64: out->nums[key] = static_cast<double>(rd.Get<std::uint64_t>()); break;
      case kI64: out->nums[key] = static_cast<double>(rd.Get<std::int64_t>()); break;
      case kF64: out->nums[key] = rd.Get<double>(); break;
      default: rd.ok = false; break;
    }
  }
  if (!rd.ok) {
    if (err) *err = "truncated or malformed metadata";
    return false;
  }

  out->tensors.reserve(static_cast<std::size_t>(n_tensors));
  for (std::uint64_t i = 0; i < n_tensors && rd.ok; ++i) {
    GgmlTensor t;
    t.name = rd.Str();
    const std::uint32_t nd = rd.Get<std::uint32_t>();
    t.n_dims = static_cast<int>(nd > 4 ? 4 : nd);
    for (std::uint32_t k = 0; k < nd && rd.ok; ++k) {
      const std::uint64_t ne = rd.Get<std::uint64_t>();
      if (k < 4) t.ne[k] = static_cast<long long>(ne);
    }
    t.type = ToGgml(rd.Get<std::uint32_t>());
    t.offset = static_cast<std::size_t>(rd.Get<std::uint64_t>());
    out->tensors.push_back(std::move(t));
  }
  if (!rd.ok) {
    if (err) *err = "truncated tensor table";
    return false;
  }

  // The data section starts at the next 32-byte boundary (GGUF v2+).
  out->data_offset = (rd.o + 31) & ~static_cast<std::size_t>(31);
  if (out->data_offset > out->bytes.size()) {
    if (err) *err = "data offset past end of file";
    return false;
  }
  return true;
}

int RunGgufInfo(const char* path) {
  GgufFile g;
  std::string err;
  if (!LoadGguf(path, &g, &err)) {
    std::printf("[info] %s\n", err.c_str());
    return 1;
  }
  const long long hidden = static_cast<long long>(g.Num("embedding_length"));
  const long long ffn = static_cast<long long>(g.Num("feed_forward_length"));
  const long long layers = static_cast<long long>(g.Num("block_count"));
  const long long heads = static_cast<long long>(g.Num("attention.head_count"));
  const long long kv = static_cast<long long>(g.Num("attention.head_count_kv", 0));
  long long vocab = static_cast<long long>(g.Num("vocab_size", 0));
  if (vocab == 0) {
    const GgmlTensor* emb = g.Find("token_embd.weight");
    if (emb != nullptr) vocab = emb->ne[1];
  }

  std::printf("[info] %s\n", path);
  std::printf("  architecture   %s\n", g.Str("general.architecture").c_str());
  std::printf("  name           %s\n", g.Str("general.name").c_str());
  std::printf("  layers %lld  hidden %lld  ffn %lld  heads %lld  kv %lld  head_dim %lld\n",
              layers, hidden, ffn, heads, kv > 0 ? kv : heads,
              heads > 0 ? hidden / heads : 0);
  std::printf("  vocab %lld  theta %.0f  eps %.3g\n", vocab, g.Num("rope.freq_base", 10000.0),
              g.Num("attention.layer_norm_rms_epsilon"));

  std::map<GgmlType, double> per_type;
  double total = 0.0;
  int unsupported = 0;
  for (const GgmlTensor& t : g.tensors) {
    const std::size_t bytes = RowBytes(t.type, t.ne[0]) * static_cast<std::size_t>(t.ne[1]);
    per_type[t.type] += static_cast<double>(bytes);
    total += static_cast<double>(bytes);
    if (t.type == GgmlType::Unknown) ++unsupported;
  }
  for (const auto& kvp : per_type) {
    std::printf("  %-6s %8.1f MiB  %5.1f%%\n", GgmlTypeName(kvp.first),
                kvp.second / 1048576.0, 100.0 * kvp.second / total);
  }
  std::printf("  total  %8.1f MiB in %zu tensors", total / 1048576.0, g.tensors.size());
  if (unsupported > 0) std::printf("  [%d tensors of unsupported type]", unsupported);
  std::printf("\n");
  return unsupported > 0 ? 2 : 0;
}

}  // namespace kp
