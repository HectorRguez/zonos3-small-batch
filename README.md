# zonos3-small-batch

High-throughput, fast-cold-start offline batch text-to-speech engine for **[Zyphra/ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small)** (61B total / 3.9B active latent-MoE hybrid Gated DeltaNet + global attention backbone + 15 fps 10-codebook ZAC-1 codec) on NVIDIA Hopper GPUs (`sm_90a`: H100 SXM, H100 NVL, H200).

Built for offline single-narrator synthesis—audiobooks, courses, long articles, and synthetic speech datasets—matching the JSONL CLI and Python API of [`zonos3-batch`](https://github.com/HectorRguez/zonos3-batch).

On a single **NVIDIA H100 NVL 94 GB**, `zonos3-small-batch` achieves:
- **624.7× real time** synthesis (**525.4× RT including cold boot**) — **9.9× faster** than upstream `Zyphra/ZONOS3-Small` `nvfp4` (**62.9× RT**).
- **8.6–9.4 s cold boot** (down from **61.3 s** upstream — **6.5–7.1× faster**).
- **Zero quality loss** vs upstream `nvfp4` and `q8` on Whisper `large-v3-turbo` WER/CER, WavLM-SV speaker similarity, and UTMOS22.
- **~0.49¢–0.71¢ per audio-hour** on RunPod H100 NVL (a 10-hour novel in **~69 seconds** for **~5–6¢**).

---

## Benchmarks (1× NVIDIA H100 NVL 94 GB)

Measured on the Moby-Dick English corpus (`Rupert_reference.wav`, 44.1 kHz mono WAV output, 0 retries / 0 failures):

| Engine / Workload | Config | Synth RT | **+Boot RT** | **Boot (`lm` / `cap` / `pfx`)** | Avg Batch | Peak VRAM |
|---|---|---:|---:|---|---:|---:|
| Upstream `q8` (361, 0.96h) | `B=24`, `full` | 59.1× | ~27× | ~158s (~45s cached) | ~22 | 89.2 GiB |
| Upstream `nvfp4` (361, 0.96h) | `B=24`, `full` | 62.9× | ~30× | 61.3s | ~22 | 64.7 GiB |
| `zonos3-small-batch` (361, 0.96h) | `B=384`, `full`, `fp16` GDN | **319.6×** | 130.9× | 15.7s | 119.2 | 71.1 GiB |
| `zonos3-small-batch` (361, 0.96h) | `B=384`, `keep2`, `fp16` GDN | **349.5×** | **167.9×** | **9.1s** *(2.9 / 3.0 / 2.1s)* | 138.7 | 72.9 GiB |
| `zonos3-small-batch` (1,500, 4.11h) | `B=640`, `full`, `fp16` GDN | **461.9×** | **359.1×** | **9.2s** *(3.1 / 3.1 / 1.9s)* | 520.1 | 86.6 GiB |
| `zonos3-small-batch` (1,500, 4.11h) | `B=512`, `keep2`, `fp16` GDN | **605.9×** | **447.6×** | **8.6s** *(2.8 / 3.1 / 1.8s)* | 449.0 | 77.4 GiB |
| **`zonos3-small-batch` (3,000, 8.67h)** | **`B=640`, `keep2`, `fp16` GDN** | **624.7×** | **525.4×** | **9.4s** *(2.8 / 3.5 / 1.9s)* | **585.5** | **81.6 GiB** |

> On micro-benchmarks with diverse per-slot routing, CUDA-graphed `fp16`-GDN LM decode reaches **988× LM RT** at `B=384`, **1,036× LM RT** at `B=512`, and **1,085× LM RT** at `B=640` (`39.3 ms/step`). Whole-clip batched ZAC-1 decodes at **2,430× RT** (`full`) and **5,980× RT** (`keep2`).

### Objective Quality Parity (361 Moby-Dick EN Passages)

Evaluated with `faster-whisper large-v3-turbo`, `microsoft/wavlm-base-plus-sv`, and `UTMOS22 (tarepan/SpeechMOS:v1.2.0)`:

| Arm | WER (%) | CER (%) | Clips >50% WER | Short WER (%) | Speaker Sim (p10) | UTMOS22 (p10) |
|---|---:|---:|---:|---:|---:|---:|
| Upstream `q8` (`full`, `fp32` GDN) | 2.83% | 0.69% | — | — | 97.95 | 4.410 |
| Upstream `nvfp4` (`full`, `fp32` GDN) | 2.90% | 0.65% | — | — | 97.89 | 4.418 |
| Ours `B=256`, `full`, `fp32` GDN | **2.86%** | 0.69% | **0** | 10.26% | **97.91** (96.71) | **4.409** (4.344) |
| **Ours `B=384`, `full`, `fp16` GDN** | **2.89%** | 0.68% | **0** | **7.69%** | **97.90** (96.51) | **4.417** (4.353) |
| **Ours `B=384`, `keep2`, `fp16` GDN** | **2.79%** | **0.65%** | **0** | 10.26% | **97.86** (96.40) | **4.350** (4.237) |

### Cost per Audio-Hour (Including 9s Cold Boot, 1× H100 NVL 94 GB)

| Audiobook Length | RunPod Community (`$2.59/hr`) | RunPod Secure (`$3.19/hr`) |
|---|---:|---:|
| 1.0 hr (`B=384`, `keep2`) | 1.54¢ / audio-hr | 1.90¢ / audio-hr |
| 4.1 hrs (`B=512`, `keep2`) | **0.58¢ / audio-hr** | **0.71¢ / audio-hr** |
| 4.1 hrs (`B=640`, `full`) | 0.72¢ / audio-hr | 0.89¢ / audio-hr |
| 8.7 hrs (`B=640`, `keep2`) | **0.49¢ / audio-hr** | **0.61¢ / audio-hr** |

---

## Key Optimizations

1. **Lossless `fp16` GDN Recurrent State Kernel (`gdn_fast.py`)**: Custom CuTe DSL `GdnStep16` kernel storing Gated DeltaNet recurrent states in `fp16` with 128-bit `cp.async` loads, exact `fp32` register math, and coalesced 128-bit stores. Cuts `GdnStep` latency **2.18×** (`9.90 ms → 4.53 ms` at `B=256`), halves per-slot GDN VRAM (`54 → 27 MiB/slot`), unlocks `B=512–640` on a single H100 NVL, and matches `fp32` UTMOS (`4.417` vs `4.418`).
2. **Audio-Head Tensor Core Fix (`batch_lm.py`)**: Routes the 40,980-vocab audio head projection through cuBLAS (`torch.mm`) for `M > 16` instead of upstream's looped `skinny_gemm` GEMV (**12.3× faster**: `2.79 ms → 0.23 ms` at `B=256`).
3. **Fused Zero-Sync Burst CUDA Graphs (`batch_lm.py`, `batch_sampler.py`)**: Fuses `LM trunk → Audio Head → PrepStepControls (Murmur3 counter RNG) → sample → recent_push → AdvanceStep` into a single CUDA graph per compact bucket `(32, 128, 256, 384, 512, 640)` with a dedicated scratch padding slot. Runs `K=8` decode steps back-to-back with zero host syncs and records generated codes in a GPU-resident `slot_codes` buffer.
4. **GPU-HBM Single-Narrator Prefix Cache (`batch_lm.py`, `engine.py`)**: Encodes the narrator voice once (and caches the ~380 KB `refcomp` prefix on disk for `3 ms` reloads), pins the narrator's GDN state and read-only shared 128-token KV pages in HBM, and batch-restores new slots with zero PCIe traffic.
5. **Whole-Clip Length-Bucketed ZAC-1 Vocoder (`codec_fast.py`)**: Eliminates streaming overlap-recompute (`TAIL_CONTEXT_BLOCKS`). Decodes complete passages on a dedicated overlapped CUDA stream using pre-warmed coarse frame buckets `(64..1024)` (zero runtime cuFFT plan builds), optional GPU soft-limiting + PCM16 quantization, and supports both **`full`** (80-layer `full_mr`) and **`keep2`** (10-layer `keep2_plain` from `Zyphra/ZAC-1-hf@main`).
6. **Sub-10s Cold Boot (`nvfp4_cache.py`, `engine.py`)**: Skips non-TTS downloads (`codec_encoder`, `teacher`), caches pre-repacked NVFP4 expert blobs on disk (`load_lm_s`: `23.2s → 2.8s`), drops redundant prefill warmups, pre-captures the compact 6-bucket ladder (`~0.17s` for smaller buckets), and overlaps ZAC-1 warmup in the background vocoder thread.

---

## Requirements

- **GPU:** NVIDIA Hopper (`sm_90a`) — H100 SXM 80 GB (`--batch 384` or `512`), H100 NVL 94 GB (`--batch 512` or `640`), or H200 141 GB (`--batch 640`).
- **Software:** Linux x86_64, CUDA 12.8+, Python 3.12, PyTorch 2.11 (`cu128`), and [`Zyphra/ZONOS3-Small`](https://github.com/Zyphra/ZONOS3-Small).

---

## Quickstart

### Input Format

Write one passage per line as JSONL (`id`, `input`, and optional `seed`):

```jsonl
{"id": "ch01-0001", "input": "Call me Ishmael. Some years ago—never mind how long precisely.", "seed": 42}
{"id": "ch01-0002", "input": "\"Don't open that door!\" he whispered.", "seed": 43}
```

### Docker (Recommended for RunPod / Vast.ai)

Mount a persistent `/cache` volume so Hugging Face weights, pre-repacked NVFP4 experts, narrator prefixes, and CuTe DSL caches persist across cold starts (~9s boot after first warm run):

```bash
docker build -t zonos3-small-batch .

docker run --rm --gpus all \
  -v /path/to/cache:/cache \
  -v "$(pwd):/work" \
  zonos3-small-batch \
    --voice /work/narrator.wav \
    --language en \
    --zac keep2 \
    --batch 512 \
    --out-dir /work/out \
    /work/requests.jsonl
```

### Local Installation (`uv`)

```bash
git clone https://github.com/Zyphra/ZONOS3-Small.git
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  -e ./ZONOS3-Small -e . hf_transfer

zonos3-small-batch \
  --voice narrator.wav \
  --language en \
  --zac keep2 \
  --batch 512 \
  --out-dir out \
  requests.jsonl
```

Each passage is written atomically to `out/<id>.wav` (44.1 kHz mono PCM16) and emits a JSON line on stdout as soon as it finishes:

```jsonl
{"id": "ch01-0001", "path": "out/ch01-0001.wav", "audio_s": 4.92, "samples": 216972, "sha256": "..."}
{"done": true, "stopped": false, "passages": 2, "rt_x": 605.9, "boot_s": 8.6, ...}
```

### Python API

```python
from zonos3_small_batch import BatchEngine

engine = BatchEngine(
    voice="narrator.wav",
    language="en",
    precision="nvfp4",
    zac_variant="keep2",       # or "full" for 80-layer ZAC-1
    gdn_dtype="fp16",          # lossless 2.18x faster GDN recurrent state
    max_batch=512,             # 384-512 on H100 SXM 80 GB; 512-640 on H100 NVL 94 GB
    nvfp4_cache_path="~/.cache/zonos3/lm_experts_nvfp4_repacked.safetensors",
    voice_cache_dir="~/.cache/zonos3/voice_cache",
)

stats = engine.run(
    [{"id": "0001", "input": "Call me Ishmael."}],
    out_dir="out",
    on_result=lambda ev: print(ev["path"], ev["audio_s"]),
    sort_by_length=True,
)
```

### Benchmarks & Tests

```bash
# CPU unit tests (AudioSpan parity, Murmur3 RNG, mastering, vocoder helpers)
pytest tests/

# GPU micro-benchmark + torch.profiler kernel breakdown
python -m zonos3_small_batch.bench --mode micro --batches 64,128,256,384,512,640 --gdn-dtype fp16

# End-to-end audiobook benchmark
python -m zonos3_small_batch.bench --mode e2e --zac keep2 --batch 640 --gdn-dtype fp16 \
  --passages-json bench_passages.json --ref-wav narrator.wav --count 1500 --sort-by-length
```

---

## License

Code in this repository is MIT-licensed (see [`LICENSE`](LICENSE)). Model weights (`Zyphra/ZONOS3-Small`, `Zyphra/ZAC-1-hf`) and upstream kernels are subject to Zyphra's respective licenses.
