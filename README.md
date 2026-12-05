# kernel-picker

**Tokens/s is bandwidth divided by bytes — here is what fraction of your GPU's
bandwidth you actually get.**

`kp` is a small CUDA toolkit for the operations that dominate **batch-1 LLM decode**.
Every kernel is reported as a fraction of the *measured* memory bandwidth of the card
it runs on, not against a spec sheet.

Status: **P0–P6 landed** — toolchain, calibrated roofline probe, measurement harness,
eleven decode-kernel variants with an fp64 reference check, a sweep, a picker that turns
the sweep into a dispatch table, and a **complete GGUF decode loop** running Qwen2.5 and
Llama-3.2 on real weights, with the matvec launches fused wherever fusing measured
faster. No BLAS, no llama.cpp, no Python at runtime.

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
A from-scratch `-Clean` build on that combination is warning-free (nvcc and MSVC).
See [TOOLCHAIN.md](TOOLCHAIN.md).

The script defaults to the Visual Studio and CUDA installation on the machine it was
written on, and takes `-VcVars`, `-VcVer`, `-Cmake`, `-Ninja` and `-Arch` when yours
differ. It fails loudly rather than picking a toolchain it was not told about.

Requirements: Windows 10/11, an NVIDIA GPU of `sm_75` or newer, CUDA 13.0, Visual
Studio 2022 with the 14.44 toolset, CMake and Ninja (the copies bundled with VS work).

There is deliberately no CI badge: the checks need a Windows toolchain and a CUDA GPU, so
`check`/`qcheck`/`probe` are a local precondition that every number here was produced
under, not a status light. A green badge from a CPU runner would say nothing about the
only thing this repo claims.

## Use

```powershell
.\build\kp.exe props              # device attributes + analytic ceilings
.\build\kp.exe smoke              # streaming-copy sanity check
.\build\kp.exe probe              # measure the real ceilings -> data/roofline.json
.\build\kp.exe bench              # validate the harness -> data/harness.csv
.\build\kp.exe check              # every kernel variant vs an fp64 reference
.\build\kp.exe sweep              # time every variant at decode shapes -> data/sweep.csv
.\build\kp.exe pick               # sweep -> dispatch table (data/profiles/sm_75.json)
.\build\kp.exe info model.gguf    # tensor inventory and per-type byte share
.\build\kp.exe qcheck             # every quantised matvec vs an fp64 reference
.\build\kp.exe decode --model model.gguf --ctx 512 --steps 256   # end-to-end tok/s
```

Run `probe` before `sweep`: the sweep scores everything against the measured ceiling in
`data/roofline.json` and refuses to run without it. `kp --help` lists the commands.

**No weights are shipped.** `--model` takes any GGUF with Qwen2/Qwen2.5 or Llama-3.x
tensors and F32/F16/Q8_0/Q4_K/Q6_K weights, so bring your own file and a GPU that has
room for it plus the KV cache.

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
.\build\kp.exe decode --model .\models\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf --ctx 512 --steps 256 --warmup 16
```

```
[decode] 12.23 ms/token  (p10 12.06  p90 12.42)  =  81.8 tok/s
[decode] 80.8 GB/s moved  =  68.8% of the 117.5 GB/s measured ceiling
```

256 timed steps after 16 warmup steps, `--ctx 512`, greedy from token 1:

| model | quant | weights | moved/token | ms/token | tok/s | GB/s | of peak |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | Q8_0 | 638.7 MiB | 502.2 MiB | 6.06 | **165.0** | 87.3 | **74.3%** |
| Qwen2.5-1.5B-Instruct | Q4_K_M | 934.7 MiB | 938.1 MiB | 12.23 | 81.8 | 80.8 | 68.8% |
| Llama-3.2-1B-Instruct | Q4_K_M | 762.8 MiB | 767.1 MiB | 9.70 | 103.1 | 83.2 | 70.8% |
| Qwen2.5-1.5B, depth 512 | Q4_K_M | 934.7 MiB | 950.3 MiB | 12.80 | 78.1 | 78.2 | 66.5% |

`moved/token` is weights read plus the residual stream, activations and KV traffic —
what the loop actually touches. It is smaller than the file for the 0.5B because that
model carries both `token_embd.weight` and `output.weight` (138 MiB each) and only one is
read per token. Starting at depth 512 costs 4.7% on the 1.5B, which is what the extra KV
bytes say it should.

Drift *within* a run is +0.1% to +1.7% (first 16 timed steps vs last 16), but the same
binary moves 2-9% *between* sessions on this chassis — `nvidia-smi` puts the memory clock
at its 4001 MHz maximum unconditionally while the SM clock sags toward 1.4 GHz of 2.1 as
the machine heat-soaks, and a 50 W limit leaves nothing to recover with. So: read `of peak`
as the portable column (its denominator is memory-bound and does not drift) and treat tok/s
as ±5%. Every A-vs-B claim in this README comes from a paired comparison instead.

### Against llama.cpp, same card, same files

llama.cpp numbers are `llama-bench` `tg128` on these same GGUF files, reported by the
card's owner (default build, no `-ngl`/`-c`). They are the target, not a straw man.

| model | kp tok/s | llama.cpp tg128 | kp / llama.cpp | implied llama.cpp GB/s |
|---|---|---|---|---|
| Qwen2.5-0.5B Q8_0 | 165.0 | 151.2 | **1.09x** | 79.5 |
| Qwen2.5-1.5B Q4_K_M | 81.8 | 86.4 | 0.95x | 85.0 |
| Llama-3.2-1B Q4_K_M | 103.1 | 112.6 | 0.92x | 90.2 |

The split is the interesting part: on **Q8_0 this loop is 9% faster than llama.cpp**, on
the two K-quant files it is 5-8% slower. Both sides carry the chassis warning above and
the llama.cpp side was measured in a session we did not control, so the defensible
reading is "ahead on Q8_0, a few percent behind on the K-quants" — not a ranking. For
scale, a cooler session of the same binary measured 84.2 and 106.6 tok/s on the two
K-quant files, i.e. 0.97x and 0.95x: the whole spread between those and the numbers above
is chassis state, which is why the table is the weakest evidence in this README.

The shape of the gap is still worth naming. Q8_0 needs no super-block scale unpacking —
one fp16 scale per 32 weights, straight `dp4a` — and kp runs its largest instance at 96%
of the ceiling, so a 9% lead there is the size curve doing the work. On the K-quant files
the dominant row is the ffn, which runs at 72% of peak; P6 closed the launch-side part of
that gap (next section), and what remains is inside the Q4_K row dot itself — worth a few
percent, not a rewrite.

### Where the time goes (measured, not guessed)

CUDA events around each group of kernels, one step of the 1.5B (`KP_BREAKDOWN=1`):

| group | ms | % of step | MiB/token | achieved | of peak |
|---|---|---|---|---|---|
| ffn: gate + up + down | 8.27 | 54% | 668 | 84.7 GB/s | 72.1% |
| lm_head + final norm + argmax | 1.69 | 11% | 183 | 113.2 GB/s | **96.4%** |
| attn q/k/v (one fused launch) | 0.78 | 5% | 49 | 65.6 GB/s | 55.8% |
| attn_output | 1.13 | 7% | 35 | 32.7 GB/s | 27.8% |
| attention (KV read + softmax) | 1.06 | 7% | 1.1 | 1.1 GB/s | 0.9% |
| 2x RMSNorm + 2x quantise | 1.37 | 9% | 0.3 | — | — |
| RoPE + KV append | 0.50 | 3% | 0.1 | — | — |
| embedding row + launch gaps | 0.02 | 0.1% | — | — | — |

*(median of three steps, `KP_BREAKDOWN=1`. The 226 event records add ~3 ms to the
instrumented step — it runs 15.4 ms against a 12.4 ms untimed median — and the host-side
gap between two dependent kernels lands in whichever group was waiting, so rows below a
millisecond swing ~2x between runs. The ffn and lm_head rows are stable to a couple of
percent; the middle rows describe where the small ops sit, not a total that adds up.)*

Three things this table says that a tok/s number cannot:

1. **The thesis survives end-to-end.** Per-launch size predicts the fraction of peak all
   the way up: 0.9% for a 1 MiB attention, 28% for the 1.3 MB `attn_output`, 56% for the
   fused q/k/v group, 72% for the three 7.7 MB ffn matvecs, **96% for the 183 MiB
   lm_head**. The model-level 69% is just the byte-weighted average of that same curve,
   so the "you need a bigger op" lever applies to a whole model and not only to a kernel.
2. **Launch overhead is not the problem.** ~370 kernels per token (13 per layer after
   P6), yet the embedding row plus every inter-kernel gap on the step is **0.1%** of the
   wall clock: the host runs ahead and the GPU never waits. A CUDA-graph replay of the
   step would buy ~nothing here — worth measuring before writing one, which is why it was
   measured.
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

### P6: what actually moved, and what didn't

The breakdown above pointed at the small launches, so the fixes went after them. Neither
claim rests on comparing two process runs — see the last subsection for why that cannot
work on this card — so each is measured with a paired A/B inside one process (`KP_AB`),
which alternates the two variants token by token and reports the median of each plus how
often the pair went the same way.

**1. One launch per matvec group instead of three** (`LaunchGemv3`). The k and v matvecs
are 128 rows each on these models: 16 blocks of 8 warps, one block per SM, a full wave
spent on 1/8th of the machine. Fused with q, they ride in the same waves as q's rows.

A = the shipped fused path, B = the same step with one group taken apart again, 128
paired steps per row at depth 512:

| model | group split again | A (fused) | B (split) | delta | A faster in |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | q/k/v | 12.353 ms | 12.841 ms | **-3.80%** | 127/128 |
| | gate/up | 12.472 ms | 12.556 ms | -0.67% | 99/128 |
| | both | 12.264 ms | 12.528 ms | -2.11% | 123/128 |
| Qwen2.5-0.5B | q/k/v | 6.147 ms | 6.727 ms | **-8.63%** | 128/128 |
| | gate/up | 6.145 ms | 6.244 ms | -1.58% | 97/128 |
| | both | 6.136 ms | 6.449 ms | -4.86% | 120/128 |
| Llama-3.2-1B | q/k/v | 10.183 ms | 10.418 ms | -2.26% | 112/128 |
| | gate/up | 10.136 ms | 10.203 ms | -0.66% | 98/128 |
| | both | 9.765 ms | 9.935 ms | -1.71% | 119/128 |

*(each row is a separate process, which is why the A column moves ~2% between rows: the
card changed state between them. The delta and the win rate are the result; the absolute
ms are not.)*

The 0.5B gains most because its k/v matvecs are the same 16 blocks as everyone else's
while every other op in the step is smaller: the wasted wave was the largest share of
*its* step. Same code, same trick, three different sizes of win — which is the whole
thesis of the repo applied to launches instead of kernels. Gate and up fuse too, but
they are 8960 rows each, so that win is one launch instead of two rather than a saved
wave, and it shows: a seventh of the size with a ninth of the confidence in the win rate.

**The rows do not add up, and that is a finding.** On the 1.5B, splitting q/k/v alone
costs 3.8% while splitting everything costs 2.1% — less than its own largest part. When
the step has more launches, the extra ones overlap each other's ramp-down, so the
marginal cost of a launch depends on what else is in flight. A decomposition measured
one group at a time is not a budget you can extrapolate from.

**2. Rejected: a persistent grid to remove the tail waves.** The obvious next step from
the same reasoning — a matvec that launches 1120 blocks on a card that holds 128 runs
8.75 waves, and the fraction of a wave at the end is dead time, so cap the grid at the
resident count and let each block stride over rows. It is a clean idea and it is wrong:

| model | capped grid | full grid | delta | capped faster in |
|---|---|---|---|---|
| Qwen2.5-1.5B | 13.067 ms | 12.607 ms | **+3.65%** | 4/128 pairs |
| Qwen2.5-0.5B | 6.234 ms | 6.076 ms | +2.60% | 5/128 pairs |
| Llama-3.2-1B | 10.387 ms | 9.948 ms | +4.42% | 5/128 pairs |

Not a small loss, and not ambiguous: it was slower in 371 of 384 pairs. The first
explanation to check was occupancy, since a loop keeps its state live across iterations
— `cuobjdump -res-usage` says 41 registers per thread for the loop version against 37
for the shipped one (62 against 61 once the three groups are fused), so occupancy is
identical and the explanation is not that. Our best guess is that short-lived blocks
hand their slot to a fresh block that starts issuing loads immediately, while a
persistent block's next row waits behind its own last one; the honest statement is that
we measured the loss and cannot prove the mechanism, which is why the idea is written
down here instead of deleted.

**What did not move:** the `attn_output` split-K idea and a CUDA-graph replay are still
unmeasured guesses, and both are now *smaller* prizes than they looked in the pre-P6
breakdown: the two attention matvecs together are 12% of the step now, not 15%, and a
third of that 12% is `attn_output` at 28% of peak — so the ceiling on splitting it is a
few percent. Worth doing, not worth claiming.

### The instrument: why cross-run A/B is not allowed in this repo

The same binary, same model, same flags, measured twice twenty minutes apart: 12.27 and
13.04 ms/token. The card is a 50 W laptop TU117 whose memory clock sits at its 4001 MHz
maximum regardless of load (so the *bandwidth* ceiling really is stable at 117.5 GB/s),
while its SM clock wanders between roughly 1.4 and 1.9 GHz as the chassis heat-soaks —
`nvidia-smi` reports no throttle flag at all, just a 73 C idle temperature and a power
limit it cannot exceed. Decode is ~70% bandwidth-bound and ~30% clock-bound, so a whole
model moves by up to 9% with nothing but time.

Two consequences, both now built into the tool:

- **`KP_AB=1|2|3`** runs the timed loop with the launches split on alternate tokens —
  `1` = every group, `2` = only gate/up, `3` = only q/k/v — and prints the median of each
  side plus the paired win rate. 127/128 is evidence; two runs five minutes apart are not.
- The 256-step loop reports `drift: first 16 steps / last 16 steps` — +0.1% in a cool
  session, +1.7% in a heat-soaked one; the clock settles inside the warmup. The variation is *between* runs,
  which is exactly what a short benchmark (llama-bench's `tg128` is about two seconds of
  load) does not see. Treat every absolute number here, including the comparison below,
  as carrying a few percent of chassis state.


## Roadmap

| stage | content | state |
|---|---|---|
| P0 | toolchain, device props, timing scaffolding | done |
| P1 | measurement harness (L2 flush, reps, percentiles, CSV) | done |
| P2 | calibrated probe: HBM, smem, fp32, fp16 `mma`, `dp4a` | done |
| P3 | Tier-0 (sm_75) decode kernels, 11 variants | done |
| P4 | picker: sweep -> dispatch table | done |
| P5 | end-to-end GGUF decode, 3 models, llama.cpp comparison, per-group accounting | done |
| P6 | fuse q/k/v + gate/up into single launches; paired A/B harness; persistent grid tried, rejected | done |
| P7 | split-K for `attn_output`; fuse silu into the quantise; both via the paired A/B | next |
| P8 | `ncu` counters + roofline plots (`cuobjdump` res-usage is already used above) | |
| P9 | a second profile from an `sm_86`/`sm_89` card, to show the picker re-picking | |

## Out of scope

Prefill / compute-bound wins on Turing, models exceeding VRAM, multi-GPU, and anything
requiring cuDNN or CUDA PyTorch interop. `docs/` is a private, git-ignored scratch area.

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright 2026 Seer09. Use it,
fork it, ship it inside a product; keep the notice and the patent grant.

The GGUF reader and the Q4_K/Q6_K/Q8_0 block layouts follow the format that ggml defines,
so files produced by that ecosystem load here unmodified. No code is shared with it, and
`llama.cpp`/`ggml` are their authors' work: this project is not affiliated with them.
