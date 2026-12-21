# NemoChonk-Nano-95B-A7B on Intel Arc Pro B70 (`v1.4.2-rc1`)

Full SOTA GPU serving for Mistral 5 Nano (**`NemoChonk-Nano-95B-A7B-Preview`**) on **2× and 4× Intel Arc Pro B70 (32 GiB)** GPUs in B-Line (`v1.4.2-rc1` pre-release) — built on the community GPU port by **`@TanWeiXuan`** (`#51`) and **`@deriknel`** (`#53`, `#54`, `#55`, `#56`, `#72`).

## What's New in `v1.4.2-rc1`

- **Native `MXFP4 + Q8_0` Safetensors Pack (`51.3 GiB` incl. MTP, `KL = 0.00467` vs BF16):** Bit-exact copy of all `28/28` Mistral OCP `MXFP4` expert layers (`57,344` tensors) + `Q8_0` dense trunk + exact `BF16` DSA sparse indexers & routers + `F32` norms (`-42.4%` active decode bytes/tok). Also remains compatible with legacy GGUF/`.i4` packs.
- **Peer-Mailbox `TP2/EP2` & `TP4/EP4` + SYCL Step Graphs:** 12-thread parallel loader (**`15–20 s`** cold start, `~6×` faster), fused INT8-g32 peer wire (`XEN_NEMO_WIRE_I8=1`), and full `--graphs 1` decode + MTP verify graphs.
- **Native 3-Step MoE MTP (`--drafter 1 --mtp-depth 3 --graphs 1`):** EP-sharded `mtp/` sidecar (`+0.95 GiB/card` TP2, `+0.24 GiB/card` TP4) with `O(1)` device GDP verify tape rollback.
- **On-Device SYCL GPU Sampling (`XEN_NEMO_GPU_SAMPLE=1`) + `HeadCands`:** Eliminates host `262K`-vocab logit D2H + CPU softmax overhead at `temp=1.0, top_p=0.95` (`0.000 GiB` VRAM, 100% token-for-token exact parity vs CPU).
- **Full `1M` Context (`1,048,576`) via Rotated 4-Bit KV (`--kv int4`) + Native FP8 E4M3 Indexer:** Cuts `1M` KV+GDP footprint by `-68%` (`10.03 → 3.19 GiB` total), running `1M` live on both `2×` and `4×` B70 (`15.3 GiB` free/card on `4× B70`!).
- **Multi-Slot Concurrency (`--slots 1..8`) + PR `#65` KV Metrics:** Batched `Gdp::step_batch` + `Attention::step_batch` with `vllm:kv_cache_usage_perc` and `xenithium:kv_used_tokens` in `/metrics`.
- **Prefix Cache (`snap_fork`), Tier-2 RAM/NVMe Swap & Lossless Copy Lookup:** `--prefix-cache 1`, `--kv-spill-dir ram|/path` (CRC32-verified), and `--copy-lookup 1` (`0.000 GiB` VRAM, bit-exact).
- **30-Layer Pixtral Vision Tower (`1.684 GiB` `Q8-g128`):** Fast Card-0 GPU (`--vision 1`, `+1.71 GiB` on Card 0 only, `+0.000 GiB` on Card 1, `84 ms` warm encode) or zero-VRAM CPU offload (`--vision-cpu 1`, `+0.000 GiB` GPU VRAM), crediting `@deriknel` PR `#55`.

---

## Verified Live Benchmarks (`v1.4.2-rc1`, `FAULT_DELTA = 0`)

Measured through `xenithium-server` on `nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8` (`28/28` native `MXFP4` experts, `--graphs 1`, Copy Lookup OFF unless noted, `31.30 GiB` usable VRAM/card, `SEL/AER/XE delta = 0`), per [`docs/RELEASE-CONDITIONS.md`](RELEASE-CONDITIONS.md):

| Setup (`xenithium-server`, `MXFP4 + Q8_0`) | Cold Load | Max VRAM / Card | Measured Free / Card | Model-Card `temp=1.0, p=0.95` | Greedy `temp=0.0` (Labeled Separately) | Verified Checks |
|---|---:|---:|---:|---:|---:|---|
| **2× B70 `TP2` Plain (`16K`, `int8-v4`)** | `17.4 s` | `25.08 GiB` | `6.22 GiB` | **`102.3 tok/s`** | **`111.0 tok/s`** | `2,286 tok/s` prefill (`4.6K`), needle PASS |
| **2× B70 `TP2` + Native 3-Step MTP (`16K`, `int8-v4`)** | `20.5 s` | `26.03 GiB` | `5.27 GiB` | **`114.1 tok/s`** *(+11.6%)* | **`120.2 tok/s`** *(+8.3%)* | `2.24 tok/step`, det & needle PASS |
| **2× B70 `TP2` Full `1M` (`1,048,576`, `--kv int4`)** | `17.4 s` | `28.17 GiB` | `3.13 GiB` | — | — | **NIAH `2/2` PASS** (`52.4K` & `104.8K`) |
| **2× B70 `TP2` `--slots 8` + Prefix + Copy (`32K`, `int4`)** | `16.9 s` | `25.95 GiB` | `5.35 GiB` | — | **`217.8 tok/s`** *(copy)* | **`8/8` isolated (`0` leaks)**, RAM swap `6/6` |
| **2× B70 `TP2` Vision GPU / CPU (`16K`, `1.68 GiB`)** | `18.0 / 19.5 s` | `26.75 / 25.04 GiB` | `4.55 / 6.26 GiB` | — | — | Exact OCR **`1.09 s`** GPU / **`2.73 s`** CPU (`+0.00 GiB`) |
| **4× B70 `TP4` Plain (`64K`, `int8-v4`)** | `15.4 s` | `13.19 GiB` | `18.11 GiB` | **`120.0 tok/s`** | **`132.8 tok/s`** | `2,299 tok/s` prefill (`4.6K`), 32.8K NIAH PASS |
| **4× B70 `TP4` + Native 3-Step MTP (`16K`, `int8-v4`)** | `19.5 s` | `13.44 GiB` | `17.86 GiB` | **`147.4 tok/s`** *(+22.9%)* | **`153.7 tok/s`** *(+15.7%)* | `2.42 tok/step`, det & needle PASS |
| **4× B70 `TP4` Full `1M` (`1,048,576`, `--kv int4`)** | `15.4 s` | **`16.02 GiB`** | **`15.28 GiB`** | — | — | **32.8K NIAH PASS** (`15.3 GiB` free/card!) |

---

## 1. Download Verified Packs (Hugging Face)

- **Main Weight Pack (`51.3 GiB` incl. `mtp/`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8) (`KL = 0.00467` vs BF16, `SHA256SUMS` included)
- **30-Layer Vision Pack (`1.684 GiB` `Q8-g128`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8) (`0.9974` GPU / `0.9997` CPU cosine, `SHA256SUMS` included)

```bash
hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8 --local-dir ~/models/nemo-mxfp4-q8
(cd ~/models/nemo-mxfp4-q8 && sha256sum -c SHA256SUMS && cd mtp && sha256sum -c SHA256SUMS)

# Optional Vision Tower (GPU or zero-VRAM CPU offload)
hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8 --local-dir ~/models/nemo-vision-q8
(cd ~/models/nemo-vision-q8 && sha256sum -c SHA256SUMS)
```

---

## 2. Build (Linux, NEO `26.44`, oneAPI `2026.2`)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DXENITHIUM_NEMOCHONK=ON -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target xenithium-server xenithium-nemochonk xenithium-test-nemochonk-host -j8
```

---

## 3. Launch Commands

### 2× Arc Pro B70 (`TP2`) with Native 3-Step MTP
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 \
  --host 127.0.0.1 --port 8000 \
  --tp 2 --kv int8-v4 --context 16384 --slots 1 \
  --drafter 1 --mtp-depth 3 --graphs 1 --warmup 1
```

### 4× Arc Pro B70 (`TP4`) with Native 3-Step MTP
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1,2,3"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 \
  --host 127.0.0.1 --port 8000 \
  --tp 4 --kv int8-v4 --context 16384 --slots 1 \
  --drafter 1 --mtp-depth 3 --graphs 1 --warmup 1
```
*(Raise `--context` up to `65536` in `int8-v4` or `1048576` in `--kv int4`.)*

### Full `1M` Context (`--kv int4`), Multi-Slot (`--slots 8`), RAM Swap & Copy Lookup
```bash
# Full 1M context (1,048,576 tokens) on 2x or 4x B70
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 \
  --kv int4 --context 1048576 --slots 1 --graphs 1 --warmup 1

# 8 concurrent users + Prefix Cache + Tier-2 Host-RAM Swap + Lossless Copy Lookup
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 \
  --kv int4 --context 32768 --slots 8 \
  --prefix-cache 1 --kv-spill-dir ram --copy-lookup 1 --graphs 0 --warmup 1
```

### 30-Layer Pixtral Vision (GPU Card-0 or Zero-VRAM CPU Offload)
```bash
# GPU Card-0 Vision (+1.71 GiB VRAM on Card 0 only, ~84 ms warm encode)
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 --kv int8-v4 --graphs 1 \
  --vision 1 --vision-pack ~/models/nemo-vision-q8

# Zero-VRAM CPU Vision (+0.000 GiB GPU VRAM across all cards)
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1;opencl:cpu"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 --kv int8-v4 --graphs 1 \
  --vision-cpu 1 --vision-pack ~/models/nemo-vision-q8
```

---

## Roadmap & Credits

- **Next (`v1.4.2-rc2`):** 4-card INT8 quad wire (`+17–30%` TP4 prefill) + experimental single-card `1× B70` (`--tp 1`) support.
- **Final (`v1.4.2` Stable):** Custom zero-contamination **NemoChonk DBlaze** speculative drafter (`safetensors` + `llama.cpp` GGUF).
- **Credits & Licensing:** Built on the community NemoChonk GPU work by **`@TanWeiXuan`** (`#51`) and **`@deriknel`** (`#53–#56`, `#72`). Model weights follow the **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`). **B-Line** (Apache-2.0) is an extensively modified fork originally based on Niluthon's Xenithium (Apache-2.0, not endorsed).
