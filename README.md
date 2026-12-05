# kernel-picker

**Tokens/s is bandwidth divided by bytes — here is what fraction of your GPU's
bandwidth you actually get.**

`kp` is a small CUDA toolkit for the operations that dominate **batch-1 LLM decode**.
Every kernel is reported as a fraction of the *measured* memory bandwidth of the card
it runs on, not against a spec sheet.

Status: **P0 + P1 + P2 landed** — toolchain, device introspection, measurement harness,
and a calibrated roofline probe. Decode kernels start at P3.

## Hardware

| | |
|---|---|
| GPU | GTX 1650 (TU117), `sm_75`, 4 GiB, ~128 GB/s, 14 SMs |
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
.\build\kp.exe smoke --mib 512    # quick streaming-copy check
```

Run `probe` before `bench`: `bench` reports percentages against the measured ceiling
when `data/roofline.json` exists, and falls back to the analytic estimate otherwise.

## Method (non-negotiable)

- Every claim is a percentage of a ceiling **measured on the same card, in the same
  session** by `kp probe` — never of a spec number.
- L2 is flushed before every repetition, outside the timed region, so a small kernel
  cannot inherit a warm cache from the previous rep.
- Per-op results are median and p10/p90 over repeated measurements, not a best-of.
- Every variant is kept in the sweep, including the ones that lose.

## Measured ceilings (this card, `kp probe`)

| quantity | measured | note |
|---|---|---|
| HBM read | **117.6 GB/s** | 91.8% of the 128.0 GB/s analytic figure |
| HBM copy (read+write) | 110.6 GB/s | 86.4% analytic |
| shared memory | 3770 GB/s | = 16 SMs x 128 B/clk x ~1.84 GHz |
| fp32 (FFMA) | **3.76 TFLOP/s** | 1024 lanes x 2 x 1.84 GHz |
| fp16 packed (`hfma2`, CUDA cores) | 7.43 TFLOP/s | exactly 1.98x fp32, as expected |
| fp16 `mma.sync` m16n8k8 | **0.69 TFLOP/s** | see below |
| int8 `dp4a` | **15.1 TOPS** | 4 int8 MAC/lane/clk = 4x fp32 |

Every value above is cross-checked against an independent relation (lane count,
clock, or bank width) rather than taken on trust. **117.6 GB/s is the number the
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

## Roadmap

| stage | content | state |
|---|---|---|
| P0 | toolchain, device props, timing scaffolding | done |
| P1 | measurement harness (L2 flush, reps, percentiles, CSV) | done |
| P2 | calibrated probe: HBM, smem, fp32, fp16 `mma`, `dp4a` | done |
| P3 | Tier-0 (sm_75) decode kernels | next |
| P4 | picker: profile → dispatch table | |
| P5 | end-to-end GGUF decode with per-op bandwidth accounting | |
| P6 | `ncu` + SASS evidence, roofline plots, "where we lose and why" | |

## Out of scope

Prefill / compute-bound wins on Turing, models exceeding VRAM, multi-GPU, and anything
requiring cuDNN or CUDA PyTorch interop. `docs/` is a private, git-ignored scratch area.
