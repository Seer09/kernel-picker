# kernel-picker

**Tokens/s is bandwidth divided by bytes — here is what fraction of your GPU's
bandwidth you actually get.**

`kp` is a small CUDA toolkit for the operations that dominate **batch-1 LLM decode**.
Every kernel is reported as a fraction of the *measured* memory bandwidth of the card
it runs on, not against a spec sheet.

Status: **P0–P5 landed** — toolchain, calibrated roofline probe, measurement harness,
eleven decode-kernel variants with an fp64 reference check, a sweep, a picker that turns
the sweep into a dispatch table, and a **complete GGUF decode loop** running Qwen2.5 and
Llama-3.2 on real weights. No BLAS, no llama.cpp, no Python at runtime.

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
.\build\kp.exe qcheck             # every weight format vs an fp64 reference
.\build\kp.exe decode --model M.gguf --ctx 512 --steps 256   # end-to-end tok/s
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

## End-to-end decode (P5)

`kp decode` is a working batch-1 inference loop: GGUF v3 reader, F32/F16/Q8_0/Q4_K/Q6_K
weights, Qwen2/Qwen2.5 and Llama-3.x tensor layouts, GQA, RoPE taken from metadata
(NeoX half-split), RMSNorm, SwiGLU, tied or untied output head, fp16 KV cache,
online-softmax attention split over 16 blocks, and argmax on the device so the token
never round-trips to the host inside the loop. One binary, no cuBLAS, no llama.cpp.

```powershell
.\build\kp.exe decode --model D:\Projects\Models\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf --ctx 512 --steps 256 --warmup 16
```

```
[decode] 12.23 ms/token  (p10 11.96  p90 12.62)  =  81.8 tok/s
[decode] 80.8 GB/s moved  =  68.8% of the 117.5 GB/s measured ceiling
```

256 timed steps after 16 warmup steps, `--ctx 512`, greedy from token 1:

| model | quant | weights | moved/token | ms/token | tok/s | GB/s | of peak |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | Q8_0 | 638.7 MiB | 502.2 MiB | 6.33 | **157.9** | 83.5 | **71.1%** |
| Qwen2.5-1.5B-Instruct | Q4_K_M | 934.7 MiB | 938.1 MiB | 12.23 | 81.8 | 80.8 | 68.8% |
| Llama-3.2-1B-Instruct | Q4_K_M | 762.8 MiB | 767.1 MiB | 9.68 | 103.3 | 83.4 | 71.0% |
| Qwen2.5-1.5B, depth 512 | Q4_K_M | 934.7 MiB | 950.3 MiB | 12.80 | 78.1 | 78.2 | 66.5% |

`moved/token` is weights read plus the residual stream, activations and KV traffic —
what the loop actually touches. It is smaller than the file for the 0.5B because that
model carries both `token_embd.weight` and `output.weight` (138 MiB each) and only one is
read per token. Starting at depth 512 costs 4.7% on the 1.5B, which is what the extra KV
bytes say it should. Clock drift across the 256 timed steps is +0.1% to +3.8% (first 16
steps vs last 16), so a number from a cold process is at most ~4% optimistic — the probe
ceiling is scored on the same terms.

### Against llama.cpp, same card, same files

llama.cpp numbers are `llama-bench` `tg128` on these same GGUF files, reported by the
card's owner (default build, no `-ngl`/`-c`). They are the target, not a straw man.

| model | kp tok/s | llama.cpp tg128 | kp / llama.cpp | implied llama.cpp GB/s |
|---|---|---|---|---|
| Qwen2.5-0.5B Q8_0 | 157.9 | 151.2 | **1.04x** | 79.5 |
| Qwen2.5-1.5B Q4_K_M | 81.8 | 86.4 | 0.95x | 85.0 |
| Llama-3.2-1B Q4_K_M | 103.3 | 112.6 | 0.92x | 90.2 |

The split is the interesting part: on **Q8_0 this loop is 4% faster than llama.cpp**, on
the two K-quant files it is 5-8% slower. Q8_0 is the format whose row dot needs no
super-block scale unpacking — one fp16 scale per 32 weights, straight `dp4a` — and kp
already runs its largest instance at 97% of the measured ceiling. Q4_K/Q6_K is where
llama.cpp's `vec_dot` and its q/k/v fusion earn their keep. That is the concrete gap left
on the table, and it is worth ~4-6 GB/s of achieved bandwidth, not a rewrite.

### Where the time goes (measured, not guessed)

CUDA events around each group of kernels, one step of the 1.5B (`KP_BREAKDOWN=1`):

| group | ms | % of step | MiB/token | achieved | of peak |
|---|---|---|---|---|---|
| ffn: gate + up + down | 7.984 | 58.0% | 668 | 87.7 GB/s | 74.6% |
| lm_head + final norm + argmax | 1.686 | 12.2% | 183 | 113.6 GB/s | **96.7%** |
| attn q/k/v + attn_output | 2.111 | 15.3% | 84 | 41.8 GB/s | 35.5% |
| attention (KV read + softmax) | 0.990 | 7.2% | 1.1 | 1.1 GB/s | 0.9% |
| 2x RMSNorm + 2x quantise | 0.639 | 4.6% | 0.3 | — | — |
| RoPE + KV append | 0.281 | 2.0% | 0.1 | — | — |
| embedding row + launch gaps | 0.016 | 0.1% | — | — | — |

*(one step, `KP_BREAKDOWN=1`. The 226 event records stretch that step from a 12.34 ms
median to 13.78 ms (+12%) and the sub-millisecond rows vary ~30% between runs; the ffn,
lm_head and attention rows are stable to a few percent.)*

Three things this table says that a tok/s number cannot:

1. **The thesis survives end-to-end.** Per-launch size predicts the fraction of peak all
   the way up: 0.9% for a 1 MiB attention, 36% for the 1-3 MB attention matvecs, 75% for
   the 7.7 MB ffn matvecs, **97% for the 183 MiB lm_head**. The model-level 69% is just
   the byte-weighted average of that same curve, so the "you need a bigger op" lever
   applies to a whole model and not only to a kernel.
2. **Launch overhead is not the problem.** ~450 kernels per token (16 per layer), yet the
   embedding row plus every inter-kernel gap on the step is **0.1%** of the wall clock:
   the host runs ahead and the GPU never waits. A CUDA-graph replay of the step would buy
   ~nothing here — worth measuring before writing one, which is why it was measured.
3. **Attention is 7% of the clock and 0.1% of the bytes.** It is pure latency: the
   online-softmax chain over ~40 KV positions x 12 heads, split up to 16 ways, sits at
   ~1% of peak, and no bandwidth trick touches it. Splitting the KV range less
   aggressively at shallow depth bought only 0.6% — which is the point: the bytes were
   never the cost, so the fix has to shorten the dependency chain.

### The bug that only fell out of the end-to-end check

Per-op `qcheck` passed at 1e-6 while the whole model generated nonsense. Diffing the
runner against an independent numpy forward pass, block by block, localised it: on this
toolchain **every `__float2half*` intrinsic in device code returned a value with the
mantissa truncated to 2 bits** — `0x19c2` (the correct fp16 of 0.0028120) came back as
`0x1900`, and `-0.028412` came back as `-0.027344`. That is up to 13% error on every
quantisation scale and every KV entry, smeared over 24 layers.

The fix is a hand-written round-to-nearest-even converter (`FloatToHalfBits` in
`include/kp/quant.cuh`), now the *only* fp32->fp16 path in the project, host and device,
and it matches numpy bit for bit. After it: the 28 super-block scales come back hex for
hex identical to the reference, and the greedy tokens match the reference for three
consecutive steps (`14582, 220, 16`) with logits within 0.7%.

Lesson recorded for whoever adds the next op: a per-op reference check cannot see a bug
that lives in the *glue* between ops. The end-to-end numpy cross-check is part of the
test suite now, not a debugging aid.

### How the runner is checked

- `kp qcheck` — every weight format against an fp64 reference: worst rel err **4.0e-06**.
- In-run attention self-check — random q/K/V through the split-KV path vs an fp64 host
  reference: worst rel err **9.6e-06** (1.5B), **1.4e-05** (0.5B), **2.3e-05** (Llama).
- Independent numpy forward pass: 3/3 greedy tokens identical to kp.
- The greedy loop is a *timing* benchmark, not a bit-comparison against llama.cpp. kp
  keeps the residual stream in fp32 and quantises activations per 32-block, so its tokens
  agree with the numpy reference; they are not required to agree with llama.cpp's own
  rounding order.

### Known gap: the attention matvecs

`attn q/k/v + attn_output` runs at **35.5%** of peak: 2.1 ms and 15% of the step to move
8.9% of the bytes, against 75% for the ffn and 97% for the lm_head. Every op in that
group is 1-3 MB, which is exactly the range where the sweep already measured 35-50%, so
this is not a new disease — it is the size curve of the card, seen from inside a model.
Two experiments, in order of expected value:

1. **Fuse q/k/v into one launch** (a row->tensor table, one activation read, one grid of
   1792+ rows instead of three launches of 1536/128/128). The k and v matvecs are 16
   blocks today — one per SM — which cannot fill the card; fused, they ride behind the q
   rows in the same wave.
2. **Split K for `attn_output`** (1536x1536): 4 partial blocks per row plus a small
   reduce, doubling the block count and cutting the tail.

The sweep's own 1.3 MiB row says ~50% is reachable, so the realistic ceiling for this
group is ~1.5 ms instead of 2.1 ms: roughly 5% of the step, which is most of the gap to
llama.cpp on the two K-quant models.

## Roadmap

| stage | content | state |
|---|---|---|
| P0 | toolchain, device props, timing scaffolding | done |
| P1 | measurement harness (L2 flush, reps, percentiles, CSV) | done |
| P2 | calibrated probe: HBM, smem, fp32, fp16 `mma`, `dp4a` | done |
| P3 | Tier-0 (sm_75) decode kernels, 11 variants | done |
| P4 | picker: sweep -> dispatch table | done |
| P5 | end-to-end GGUF decode, 3 models, llama.cpp comparison, per-group accounting | done |
| P6 | fuse q/k/v into one matvec launch (the measured 13%-of-step gap) | next |
| P7 | `ncu` counters + roofline plots (`cuobjdump` res-usage is already used above) | |
| P8 | a second profile from an `sm_86`/`sm_89` card, to show the picker re-picking | |

## Out of scope

Prefill / compute-bound wins on Turing, models exceeding VRAM, multi-GPU, and anything
requiring cuDNN or CUDA PyTorch interop. `docs/` is a private, git-ignored scratch area.
