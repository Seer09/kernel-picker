# Toolchain notes (Windows + CUDA 13.0 + MSVC)

Verified on the development machine. Read this before touching the build.

## 1. MSVC 14.51 does not work. Pin 14.44.

`CUDA/v13.0/include/crt/host_config.h:162` contains:

```c
#if _MSC_VER < 1920 || _MSC_VER >= 1950
#error -- unsupported Microsoft Visual Studio version! ...
```

| toolset | `_MSC_VER` | nvcc 13.0 |
|---|---|---|
| 14.44.35207 | 1944 | works |
| 14.51.36231 | 1951 | **rejected** |

`vcvars64.bat` selects the newest toolset by default, so it picks the rejected one.
Pin the supported toolset explicitly:

```
vcvars64.bat -vcvars_ver=14.44
```

`build.ps1` does this on every invocation. Getting it wrong produces an `unsupported
Microsoft Visual Studio version` error that looks like a broken CUDA install but is not.

## 2. CUDA 13.0 still supports sm_75

CUDA 13.0 dropped Maxwell, Pascal and Volta. Turing (`sm_75` — GTX 16xx, RTX 20xx, T4)
is retained. It is also the most feature-poor target in the supported family, which is
why it is the right reference tier:

- has `dp4a`, fp16 `mma.sync.m16n8k8`, `__ldg`
- has **no** `cp.async`, no TF32, no BF16, no 2:4 sparsity, no TMA, no clusters

## 3. cuBLAS lives in `bin/x64`

CUDA 13.0 puts runtime DLLs under `CUDA/v13.0/bin/x64/` (not `bin/` as in 12.x).
That directory is on `PATH`, so the vendor baseline links and runs without extra setup.

## 4. Everything stays on the D: drive

`build.ps1` points `TMP`/`TEMP` at `<repo>/.tmp` for the build process. This keeps
nvcc's `tmpxft_*` intermediates off `C:` and on `D:`, and avoids failures when the
system temp directory is restricted.

## 5. Python is for plots only

There is no CUDA-enabled PyTorch for Python 3.14 here (the installed build is
`2.15.0+cpu`), so the measurement path has no Python dependency. Python is used only to
render `numpy`/`matplotlib` plots from the emitted CSVs, both already installed.
