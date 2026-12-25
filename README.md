# zonos3-small-batch

A fast offline batch engine for [ZONOS3-Small-TTS-Pruned-42B-NVFP4](https://huggingface.co/HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4), a speech-only cut of Zyphra's [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) that fits a 32 GB GPU such as an RTX 5090. Give it a JSONL file of passages and a reference voice, and it writes one WAV per passage. It is built for audiobooks, courses, long articles and speech datasets, where total throughput matters and time to first audio does not.

The pruned NVFP4 checkpoint on Hugging Face drops the experts that only chat and transcription use, shrinking the model from 61B parameters to 42.5B and the weights from 34.7 to 24.8 GiB so it runs comfortably on 32 GB and 48 GB cards. The experts that stay are bit-for-bit Zyphra's. On 361 passages of *Moby-Dick* with the same seeds, word error rate was 4.90% against 5.05% for the full model, and UTMOS naturalness was 4.35 for both.

## Samples

25-second excerpts from full public-domain audiobooks rendered with this engine and [ZONOS3-Small-TTS-Pruned-42B-NVFP4](https://huggingface.co/HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4) (`keep2` vocoder):

**The Canterville Ghost** — Rupert (English UK)

https://github.com/user-attachments/assets/b3c1a531-7018-4594-a0d8-5399e528c3fb

**The Gift of the Magi** — Imogen (English UK)

https://github.com/user-attachments/assets/14804b30-9308-4fa5-8c76-05c22a9447ea

**Cuentos de la selva** — Mateo (Spanish)

https://github.com/user-attachments/assets/c3630df5-2016-4d56-bd85-3ad8ff0c7202

**Leyendas** — Clara (Spanish)

https://github.com/user-attachments/assets/52a46d1d-6087-48df-b425-39f1598fc2b6

## Performance

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/throughput-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/throughput-light.svg?v=3" />
    <img alt="Synthesis speed on the 1-hour excerpt as a multiple of real time. Full 61B weights: H100, 94 GB, batch 384: 404x; Half an RTX PRO 6000, 48 GB, batch 80: 105x; RTX 5090, 32 GB: does not fit in 32 GB. Pruned 42.5B weights: H100, 94 GB, batch 384: 403x; Half an RTX PRO 6000, 48 GB, batch 192: 139x; RTX 5090, 32 GB, batch 80: 169x." src="assets/throughput-light.svg?v=3" width="100%" />
  </picture>
</p>

<sub>Multiples of real time on the same 1-hour *Moby-Dick* excerpt (361 passages, `keep2` vocoder), for synthesis only: loading the model is not included. On the H100 NVL (94 GB), both checkpoints hit ~403–404× at batch 384 while the pruned weights use 10 GiB less VRAM (57.3 vs 67.4 GiB). On the 48 GB half RTX PRO 6000 (`2g.48gb` MIG slice on Cloud Run), pruning frees enough VRAM to raise the batch from 80 to 192, lifting throughput from 105× to 139× (+32%). On the 32 GB RTX 5090, the full 34.7 GiB weights do not fit, while the pruned weights run at 169× (median of four runs, 165× to 177×).</sub>

Longer jobs run faster because the batch stays full for more of the run.

## Quickstart

You need Linux, NVIDIA driver 570 or newer, about 35 GB of disk and one of these:

| GPU | Pruned 42.5B | Full 61B |
|---|---|---|
| RTX 5090, 32 GB | `--batch 80` | — |
| Half an RTX PRO 6000, 48 GB | `--batch 192` | `--batch 80` |
| H100, 94 GB | `--batch 512` | `--batch 384` |

Write one passage per line in `requests.jsonl`. The `id` names the output file and `seed` is optional:

```jsonl
{"id": "ch01-0001", "input": "Call me Ishmael. Some years ago, never mind how long precisely."}
{"id": "ch01-0002", "input": "\"Don't open that door!\" he whispered.", "seed": 43}
```

Then build the image and run it from the folder that holds `narrator.wav` and `requests.jsonl`:

```bash
docker build -t zonos3-small-batch .

docker run --rm --gpus all -v /path/to/cache:/cache -v "$(pwd):/work" \
  zonos3-small-batch --artifact HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4 --batch 80 \
  --voice narrator.wav --ref-text "The words spoken in narrator.wav." \
  --language en --zac keep2 --out-dir out requests.jsonl
```

Keep `--artifact`: without it, the command downloads the full weights, which do not fit a 32 GB card.

The first run downloads the weights and compiles kernels, which takes minutes. Later runs reuse `/cache` and start in seconds.

Each passage becomes `out/<id>.wav` (44.1 kHz mono, 16-bit). One JSON line per finished file goes to stdout, and the last line sums up the run.

### Without Docker

```bash
git clone https://github.com/HectorRguez/zonos3-small-batch.git && cd zonos3-small-batch
git clone https://github.com/Zyphra/ZONOS3-Small.git
git -C ZONOS3-Small checkout afdf4d000d1423b11fca777fa0a9ed2958ef740c   # the commit the image pins
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  -e ./ZONOS3-Small -e ".[dev]" hf_transfer
```

This installs the `zonos3-small-batch` command, with the same options. It keeps its caches in `~/.cache/zonos3`.

### From Python

```python
from pathlib import Path
from zonos3_small_batch import BatchEngine

cache = Path.home() / ".cache/zonos3"
engine = BatchEngine(
    artifact="HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4",
    voice="narrator.wav", ref_text="The words spoken in narrator.wav.", language="en",
    zac_variant="keep2", max_batch=80,
    nvfp4_cache_path=cache / "lm_experts_nvfp4_repacked.safetensors",
    voice_cache_dir=cache / "voice_cache",
)
stats = engine.run(
    [{"id": "0001", "input": "Call me Ishmael."}],
    "out",
    on_result=lambda ev: print(ev["path"], ev["audio_s"]),
    sort_by_length=True,
)
engine.set_voice("other.wav", ref_text="The words spoken in other.wav.")  # no model reload
```

Like the command, `BatchEngine` loads the full weights unless you pass `artifact`. Unlike it, it defaults to 128 slots, no disk caches and no sorting.

## How it works

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=1" />
    <img alt="Pipeline. The CPU reads passages from a JSONL file, normalizes, tokenizes and sorts them. The GPU admits them into free slots by restoring the shared narrator prefix, decodes all slots together in bursts of 8 steps, refills finished slots, and turns finished passages into audio with the vocoder on a second CUDA stream. The CPU writes one WAV file per passage." src="assets/architecture-light.svg?v=1" width="100%" />
  </picture>
</p>

- **Large batches.** Hundreds of passages are decoded together, and a finished one is replaced from the queue right away. Long passages go first, so they don't hold up the end.
- **One narrator prefix.** The reference voice is processed once and shared by every passage.
- **No waiting on Python.** The model, sampler and bookkeeping run as one CUDA graph, eight steps at a time.
- **Half the recurrent state.** Most layers keep a large per-passage state, stored in fp16 instead of fp32. That is faster and fits more passages.
- **Whole-clip vocoder.** Audio is decoded once per finished passage, in batches, while the model keeps going.

## Development

`pytest tests/` needs no GPU and does not cover the GPU kernels. `python -m zonos3_small_batch.bench --help` lists the GPU benchmarks.

## License

MIT (see [`LICENSE`](LICENSE)). Zyphra's engine and kernels are Apache-2.0, and `gdn_fast.py` is a rewrite of its GDN kernel. The model weights carry the licenses on their model cards.
