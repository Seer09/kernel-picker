# kernel-picker

**Tokens/s is bandwidth divided by bytes — here is what fraction of your GPU's
bandwidth you actually get.**

`kp` is a small CUDA toolkit for the operations that dominate **batch-1 LLM decode**.
Every kernel is reported as a fraction of the *measured* memory bandwidth of the card
it runs on, not against a spec sheet.

Status: **P0–P4 landed** — toolchain, calibrated roofline probe, measurement harness,
eleven decode-kernel variants with an fp64 reference check, a sweep, and a picker that
turns the sweep into a dispatch table. P5 (end-to-end GGUF decode) is next and needs a
real model.

## Headline result on this card

| op | shape | fastest variant | ms | GB/s | of measured peak |
|---|---|---|---|---|---|
| `matvec_q4_k` (lm_head) | 151936x1536 | `warp_dp4a` | 1.340 | 98.4 | **83.8%** |
| `matvec_q4_k` (ffn) | 8960x1536 | `warp_dp4a` | 0.084 | 92.6 | 78.8% |
| `matvec_q4_k` (q) | 1536x1536 | `warp_dp4a` | 0.023 | 59.4 | 50.5% |
| `qkv_rope` | 1536+2x256 rows | `fused` | 0.043 | 41.8 | 35.6% |
| `attention_gqa` | 12 heads, 2 KV, 512 ctx | `split32` | 0.026 | 20.4 | 17.3% |

Same kernels, same measurement, ordered by size: the fraction of peak *is* mostly a
function of how many bytes the op moves. That is the point of the method below.

## Hardware

| | |
|---|---|
| GPU | GTX 1650 (TU117), `sm_75`, 4 GiB, ~128 GB/s spec, 16 SMs |
| Toolchain | CUDA 13.0, MSVC 14.44, CMake + Ninja (VS-bundled) |
| OS | Windows, everything on `D:` |

## Build

```powershell
.\build.ps1                  # Release, sm_75
.\build.ps1 -Clean            # wipe build/ first
.\build.ps1 -Arch '75;86;89'  # multi-arch
```

`build.ps1` pins the MSVC toolset to **14.44**. This is not optional: CUDA 13.0
hard-errors on `_MSC_VER >= 1950`, which is what the default 14.51 toolset reports.
See [TOOLCHAIN.md](TOOLCHAIN.md).

## Use

```powershell
.\build\kp.exe props              # device properties + analytic ceilings
.\build\kp.exe probe              # measure the real ceilings -> data/roofline.json
.\build\kp.exe bench              # validate the harness -> data/harness.csv
.\build\kp.exe check              # every variant vs an fp64 reference
.\build\kp.exe sweep              # time every variant at decode shapes -> data/sweep.csv
.\build\kp.exe pick               # sweep -> dispatch table (data/profiles/sm_75.json)
```

Run `probe` before `sweep`: the sweep scores everything against the measured ceiling in
`data/roofline.json` and refuses to run without it.

## Method (non-negotiable)

- Every claim is a percentage of a ceiling **measured on the same card, in the same
  session** by `kp probe` — never of a spec number.
- L2 is flushed before every repetition, outside the timed region, so a small kernel
  cannot inherit a warm cache from the previous rep.
- Clocks are ramped for 600 ms before the first timed region. Without this the first
  sweep in a fresh process measures **~25% slower** on ALU-bound ops; with it, a cold
  and a warm run agree to within 2% (`RampClocks` in `bench.cu`).
- Per-op results are median and p10/p90 over 30 repetitions, not a best-of.
- Every variant is checked against an independent fp64 reference (`kp check`) before
  it is allowed to appear in a sweep, and every variant is kept in the sweep —
  including the ones that lose.

## Measured ceilings (this card, `kp probe`)

| quantity | measured | note |
|---|---|---|
| HBM read | **117.5 GB/s** | 91.8% of the 128.0 GB/s analytic figure |
| HBM copy (read+write) | 110.6 GB/s | 86.4% analytic |
| shared memory | 3770 GB/s | = 16 SMs x 128 B/clk x ~1.84 GHz |
| fp32 (FFMA) | **3.76 TFLOP/s** | 1024 lanes x 2 x 1.84 GHz |
| fp16 packed (`hfma2`, CUDA cores) | 7.43 TFLOP/s | exactly 1.98x fp32, as expected |
| fp16 `mma.sync` m16n8k8 | **0.69 TFLOP/s** | see below |
| int8 `dp4a` | **15.1 TOPS** | 4 int8 MAC/lane/clk = 4x fp32 |

Every value above is cross-checked against an independent relation (lane count,
clock, or bank width) rather than taken on trust. **117.5 GB/s is the number the
rest of the project is scored against**, not the 128 GB/s spec.

### The tensor core surprise

`sm_75` is *not* one target. The RTX 20-series (TU104/TU106) is `sm_75` **with**
2nd-generation tensor cores; the GTX 16-series (TU116/TU117, this card) is `sm_75`
**without** them — NVIDIA's own comparison table lists GTX 16 Series Tensor Cores as
`-`. `mma.sync` still compiles and runs, but it is emulated: it measures **0.69
TFLOP/s, 0.09x plain packed `hfma2` and 0.18x scalar fp32**. Using it would be a 11x
loss against just doing the math on CUDA cores.

Consequence: no decode kernel here may be dispatched on `sm_75` alone. Capability
has to come from this probe, which is why `kp probe` exists and why its output is
committed as `data/roofline.json`.

## Decode kernels (P3)

Batch-1 decode moves one row of weights per op, so every kernel here is a
**bandwidth** problem: 0.4 TFLOP/s of math against a 117.5 GB/s ceiling. Variants
differ in how much DRAM they can keep in flight, not in how clever the math is.

| op | variants | what differs |
|---|---|---|
| `matvec_q4_k` | `scalar`, `warp_f32`, `warp_dp4a`, `block_dp4a` | dequant path (fp32 vs int8 `dp4a`) and rows-per-warp |
| `rmsnorm_q8_1` | `two_pass`, `vec4` | one thread per 32-block vs a warp per block + `float4` loads |
| `attention_gqa` | `warp`, `split8`, `split32` | one warp per head vs flash-decoding with 8/32 KV splits + merge |
| `qkv_rope` | `split`, `fused` | 5 launches and a RoPE round trip vs 1 launch, RoPE in registers |

`warp_dp4a` wins every matvec shape. The reason is visible in SASS: per Q4_K
super-block a lane owns 8 weights, which costs 16 `I2F` + 16 `FFMA` in fp32 but only
2 `IDP.4A` as int8 (plus 2 more for the min-term partial sums). Fewer instructions per
byte is not about FLOPs here — it is about having enough issue slack on 16 SMs to keep
DRAM requests in flight.

### Three things the numbers say that a benchmark table usually hides

1. **The fraction of peak is mostly a function of op size.** Identical kernel: 22.6%
   at 0.2 MiB, 50.5% at 1.3 MiB, 78.8% at 7.4 MiB, 83.8% at 126 MiB. Below ~8 MiB a
   decode op is latency-bound, not bandwidth-bound, and no kernel trick fixes that —
   only batching, fusion, or a bigger op does.
2. **Fusion wins on launches, not on bytes.** `fused` beats `split` by 1.25x while
   saving 14 KB of 1.7 MB of traffic (0.8%). It wins because it replaces 5 kernel
   launches with 1, and at 40 µs per op the launches are a real fraction of the time.
3. **Attention is the worst op on the card — and it is not a bandwidth problem.**
   The KV cache is 0.5 MiB; the op is bound by the serial online-softmax chain. One
   warp per head gets 2.9% of peak; splitting the KV range across 32 blocks and merging
   the partial softmaxes gets 17.3% (6.05x). Going from 8 to 32 splits only adds 8%,
   which says the split has saturated and the remainder is the dependency chain itself.

### Kernel bugs found by the sweep, not by review

- The attention kernels originally took their block length as a **runtime** argument.
  That alone cost **2.5–3.1x** (0.487 ms vs 0.159 ms for warp-per-head): a loop with a
  runtime bound pushes the accumulators out of registers into local memory.
  `cuobjdump -res-usage` now reports `STACK:0 LOCAL:0` for every attention kernel.
- `probe` first reported fp16 `hfma2` at 18.82 TFLOP/s, 2.5x above the hardware's own
  peak. The sum only read 3 of 8 accumulators, so the compiler deleted 5 of the 8
  FMA chains. Fixed: 7.43 TFLOP/s = 1.98x fp32. An impossible number is the most
  reliable tell there is.

## Picker (P4)

`kp pick` reads `data/sweep.csv`, takes the fastest measured variant per `(op, shape)`,
and writes `data/profiles/sm_75.json`. For a shape that was never swept it falls back
to the variant that wins most often for that op; for an op it has never seen it keeps
the caller's conservative default. The profile carries the device name and arch, so a
profile from another card cannot be silently applied.

## Roadmap

| stage | content | state |
|---|---|---|
| P0 | toolchain, device props, timing scaffolding | done |
| P1 | measurement harness (L2 flush, reps, percentiles, CSV) | done |
| P2 | calibrated probe: HBM, smem, fp32, fp16 `mma`, `dp4a` | done |
| P3 | Tier-0 (sm_75) decode kernels, 11 variants | done |
| P4 | picker: sweep -> dispatch table | done |
| P5 | end-to-end GGUF decode with per-op bandwidth accounting | next |
| P6 | `ncu` + SASS evidence, roofline plots, "where we lose and why" | |

## Out of scope

Prefill / compute-bound wins on Turing, models exceeding VRAM, multi-GPU, and anything
requiring cuDNN or CUDA PyTorch interop. `docs/` is a private, git-ignored scratch area.
