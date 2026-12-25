# zonos3-small-batch

A fast offline batch engine for [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small), Zyphra's 61B-parameter speech model. Give it a JSONL file of passages and a reference voice, and it writes one WAV per passage. It is made for audiobooks, courses, long articles and speech datasets, where total time matters and time to first audio does not.

| Engine | GPU | Job | Speed |
|---|---|---|---|
| [Zyphra's](https://github.com/Zyphra/ZONOS3-Small), 24 streams | H100 | 1 hour of audio | 63× real time |
| This one | H100 | 1 hour of audio | 301× |
| This one | H100 | 8.7 hours of audio | 625× |
| This one, [pruned weights](https://huggingface.co/HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4) | RTX 5090 | 1 hour of audio | about 165× |

<sub>Synthesis only, without the time to load the model. Zyphra's engine is built for low-latency streaming and ran its full vocoder; ours ran the smaller `keep2` vocoder, and reaches 270× on the same hour with the full one. The H100 runs predate the current code.</sub>

## Quickstart

You need Linux, NVIDIA driver 570 or newer, and one of these:

| GPU | Weights | Disk | Options |
|---|---|---|---|
| H100 / H200 | full model | ~80 GB | `--batch 256` to `384` on 80 GB, `512` on 94 GB |
| RTX 5090 | pruned for speech | ~35 GB | `--artifact HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4 --batch 80` |

Write one passage per line in `requests.jsonl`. The `id` names the output file and `seed` is optional:

```jsonl
{"id": "ch01-0001", "input": "Call me Ishmael. Some years ago, never mind how long precisely."}
{"id": "ch01-0002", "input": "\"Don't open that door!\" he whispered.", "seed": 43}
```

Then build the image and run it from the folder that holds `narrator.wav` and `requests.jsonl`:

```bash
docker build -t zonos3-small-batch .

docker run --rm --gpus all -v /path/to/cache:/cache -v "$(pwd):/work" \
  zonos3-small-batch --voice narrator.wav --ref-text "The words spoken in narrator.wav." \
  --language en --zac keep2 --out-dir out requests.jsonl
```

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
    voice="narrator.wav", ref_text="The words spoken in narrator.wav.", language="en",
    zac_variant="keep2", max_batch=384,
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

Unlike the command, `BatchEngine` defaults to 128 slots, no disk caches and no sorting.

## Options

| Option | Default | |
|---|---|---|
| `--voice`, `--ref-text` | none | Reference recording (`.wav`, `.flac`, `.mp3`) and its transcript. |
| `--language` | none | Language code such as `en` or `es`. Without it, numbers and abbreviations are not written out. |
| `--batch` | `384` | Passages spoken at once. See the table above. |
| `--zac` | `full` | Vocoder. `keep2` is faster and scores slightly lower on quality. |
| `--gain-db` | none | Fixed gain with a high-pass filter and a true-peak limiter. |
| `--min-lead-in-ms` | `0` | Retries clips that start with less silence than this. |

`--help` lists the rest, including sampling.

## Pauses

`[pause:x]` asks for a pause of `x` seconds, from 0.35 up to about 5:

```jsonl
{"id": "ch01-0003", "input": "Call me Ishmael. [pause:1.5] Some years ago, never mind how long precisely."}
```

The model decides the exact length, so expect it to be approximate, and now and then well off. A passage with only pause tags is written as exactly that much silence. Pause tags and `[speaker:k]` tags cannot share a passage.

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

On one English book and narrator with the full weights, word error rate and speaker similarity matched Zyphra's engine. `keep2` scored slightly lower on naturalness (4.35 against 4.42 UTMOS, out of 5).

## Limits

- One GPU and one narrator per run.
- A passage can be up to about 66 seconds of audio. Split longer text first.
- Clips with an implausible length are retried twice. Check `plausible` in the output if you need to be sure.
- `SIGTERM` finishes the passages already started, then exits. There is no resume: a new run regenerates every file.
- The same seed does not reproduce the audio of Zyphra's engine.
- Short jobs gain less: the model still has to load, and the batch is never full.

For a cheaper GPU, [`zonos3-mini-batch`](https://github.com/HectorRguez/zonos3-mini-batch) runs the smaller ZONOS3-Mini on a 24 GB L4. It is a little less accurate.

## Development

`pytest tests/` needs no GPU and does not cover the GPU kernels. `python -m zonos3_small_batch.bench --help` lists the GPU benchmarks.

## License

MIT (see [`LICENSE`](LICENSE)). Zyphra's engine and kernels are Apache-2.0, and `gdn_fast.py` is a rewrite of its GDN kernel. The model weights carry the licenses on their model cards.
