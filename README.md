# zonos3-small-batch

A fast offline batch engine for [ZONOS3-Small-TTS-Pruned-42B-NVFP4](https://huggingface.co/HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4), a speech-only cut of Zyphra's [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) that fits a 32 GB GPU such as an RTX 5090. Give it a JSONL file of passages and a reference voice, and it writes one WAV per passage. It powers [audioepub.com](https://audioepub.com) and is built for audiobooks, courses, long articles and speech datasets, where total throughput matters and time to first audio does not.

The pruned NVFP4 checkpoint on Hugging Face drops the experts that only chat and transcription use, shrinking the model from 61B parameters to 42.5B and the weights from 34.7 to 24.8 GiB so it runs comfortably on 32 GB and 48 GB cards. The experts that stay are bit-for-bit Zyphra's. On 361 passages of *Moby-Dick* with the same seeds, word error rate was 4.90% against 5.05% for the full model, and UTMOS naturalness was 4.35 for both.

## Samples

Excerpts from public-domain audiobooks rendered end-to-end with this engine and [ZONOS3-Small-TTS-Pruned-42B-NVFP4](https://huggingface.co/HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4) (`keep2` vocoder) for [audioepub.com](https://audioepub.com):

| Book | Voice | Language | 25 s excerpt | Full audiobook |
|---|---|---|---|---|
| *The Canterville Ghost* (Oscar Wilde) | Rupert | English (UK) | [MP3](assets/samples/canterville-ghost-rupert-en.mp3) | [Listen on audioepub.com](https://audioepub.com/audiobook/the-canterville-ghost) |
| *The Gift of the Magi* (O. Henry) | Imogen | English (UK) | [MP3](assets/samples/gift-of-the-magi-imogen-en.mp3) | [Listen on audioepub.com](https://audioepub.com/audiobook/the-gift-of-the-magi) |
| *Cuentos de la selva* (Horacio Quiroga) | Mateo | Spanish | [MP3](assets/samples/cuentos-de-la-selva-mateo-es.mp3) | [Listen on audioepub.com](https://audioepub.com/es/audiolibro/cuentos-de-la-selva) |
| *Leyendas* (Gustavo Adolfo Bécquer) | Clara | Spanish | [MP3](assets/samples/leyendas-clara-es.mp3) | [Listen on audioepub.com](https://audioepub.com/es/audiolibro/leyendas-becquer) |

## Performance

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/throughput-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/throughput-light.svg?v=1" />
    <img alt="Synthesis speed as a multiple of real time. Pruned 42.5B weights: RTX 5090, 32 GB, 1-hour excerpt, batch 80: 169x; RTX 5090, 32 GB, 23-minute excerpt, batch 80: 112x; Half an RTX PRO 6000, 48 GB, 11.2-hour book, batch 192: 144x; Half an RTX PRO 6000, 48 GB, 2.4-hour job, batch 192: 112x; Half an RTX PRO 6000, 48 GB, 23-minute excerpt, batch 192: 60x. Full 61B weights, for reference: H100, 94 GB, 1-hour excerpt, batch 384: 301x; H100, Zyphra’s engine, 1-hour excerpt, 24 streams: 63x." src="assets/throughput-light.svg?v=1" width="100%" />
  </picture>
</p>

<sub>Multiples of real time, for synthesis only: loading the model is not included. Our runs use the smaller `keep2` vocoder. The RTX PRO 6000 is a 48 GB MIG slice (`2g.48gb`) on Cloud Run. The first bar is the middle of four runs that ranged from 165× to 177×; a second voice reached 201× and 206×. The other bars are single runs. The H100 runs are explained under [The full weights](#the-full-weights).</sub>

Longer jobs run faster because the batch stays full for more of the run.

## Sixteen audiobooks

On 25 December 2026 we rendered eight books, each with two narrators, on six Cloud Run workers with half an RTX PRO 6000 each. That is 69.6 hours of audio. Synthesis averaged 96× real time, and the whole job averaged 77×.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/books-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/books-light.svg?v=1" />
    <img alt="Speed of 16 audiobook renders on half an RTX PRO 6000, as a multiple of real time: synthesis alone, then the whole job. Witch Wood (11.3 hours, English): Rupert 144x and 103x, 4 retries per 100 passages, 83 s boot; Imogen 111x and 86x, 39 retries per 100 passages, 81 s boot. Dulce dueño (7.7 hours, Spanish): Mateo 94x and 71x, 52 retries per 100 passages, 82 s boot; Clara 100x and 73x, 42 retries per 100 passages, 80 s boot. Nazarín (6.8 hours, Spanish): Mateo 94x and 68x, 51 retries per 100 passages, 82 s boot; Clara 93x and 68x, 49 retries per 100 passages, 79 s boot. The Virgin and the Gipsy (3.4 hours, English): Rupert 106x and 103x, 4 retries per 100 passages; Imogen 90x and 89x, 47 retries per 100 passages. Cuentos de la selva (1.9 hours, Spanish): Mateo 71x and 70x, 57 retries per 100 passages; Clara 70x and 70x, 57 retries per 100 passages. The Gift of the Magi (1.3 hours, English): Rupert 97x and 92x, 3 retries per 100 passages; Imogen 58x and 56x, 53 retries per 100 passages. Leyendas (1.2 hours, Spanish): Mateo 53x and 52x, 45 retries per 100 passages; Clara 49x and 48x, 57 retries per 100 passages. The Canterville Ghost (1.2 hours, English): Rupert 86x and 76x, 5 retries per 100 passages; Imogen 52x and 51x, 38 retries per 100 passages." src="assets/books-light.svg?v=1" width="100%" />
  </picture>
</p>

<sub>Batch 192, `keep2`, `--min-lead-in-ms 60`. The whole job runs from EPUB to finished M4B and includes the boot if there was one. A dash means the worker had already loaded the model for an earlier book. Hours are the mean of the two narrators.</sub>

Three things move these numbers:

- **Length.** *Witch Wood* kept 145 of the 192 slots busy on average with Rupert, and *The Canterville Ghost* only 39. A short book has too few passages to fill the batch.
- **Retries.** `--min-lead-in-ms 60` generates a clip again, up to twice, if speech starts within the first 60 ms. Rupert needed 3 to 5 retries per 100 passages. The other three voices tend to start sooner and needed 38 to 57, and each one costs a full generation. On the same text, *Witch Wood* ran at 144× with Rupert and 111× with Imogen.
- **Boot.** A cold worker takes about 80 seconds to load the weights from Cloud Storage and warm up. That cost the 11-hour *Witch Wood* with Rupert a fifth of its total time. A second book on the same worker skips it.

The six workers ran for 57 minutes in total. At Cloud Run's $1.59 per hour that is $1.51, or about 2.2¢ per hour of audio.

## Quickstart

You need Linux, NVIDIA driver 570 or newer, about 35 GB of disk and one of these:

| GPU | Option |
|---|---|
| RTX 5090, 32 GB | `--batch 80` |
| Half an RTX PRO 6000, 48 GB | `--batch 192` |

An H100 can also run [the full weights](#the-full-weights).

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

## Options

| Option | Default | |
|---|---|---|
| `--artifact` | `Zyphra/ZONOS3-Small` | Weights to load, as a Hugging Face repository or a local folder. |
| `--voice`, `--ref-text` | none | Reference recording (`.wav`, `.flac`, `.mp3`) and its transcript. |
| `--language` | none | Language code such as `en` or `es`. Without it, numbers and abbreviations are not written out. |
| `--batch` | `384` | Passages spoken at once. Set it for your GPU, as in the [Quickstart](#quickstart). |
| `--zac` | `full` | Vocoder. `keep2` is faster and scores slightly lower on quality. |
| `--gain-db` | none | Fixed gain with a high-pass filter and a true-peak limiter. |
| `--min-lead-in-ms` | `0` | Retries clips that start with less silence than this. Slower with voices that start early. |

`--help` lists the rest, including sampling.

A bigger batch is not always faster. On the 48 GB slice, a 2.4-hour job ran at 103× with batch 128, 112× with 192 and 105× with 256. The model on its own is still faster at 256 (232× against 217×), but the extra slots leave less memory for the KV cache, so fewer passages run at once.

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

## The full weights

Zyphra's original 61B checkpoint also runs here, on an H100 with about 80 GB of disk. Leave out `--artifact` and use `--batch 256` to `384` on 80 GB, or `512` on 94 GB. An H200 should work too, but we have not tested one.

| Engine | Vocoder | Job | Speed on an H100 |
|---|---|---|---|
| [Zyphra's](https://github.com/Zyphra/ZONOS3-Small), 24 streams | full | 1 hour of audio | 63× |
| This one | full | 1 hour of audio | 270× |
| This one | `keep2` | 1 hour of audio | 301× |
| This one | `keep2` | 8.7 hours of audio | 625× |

<sub>Synthesis only. Zyphra's engine is built for low-latency streaming. These runs predate the current code.</sub>

On one English book and narrator, word error rate and speaker similarity matched Zyphra's engine. `keep2` scored slightly lower on naturalness than the full vocoder (4.35 against 4.42 UTMOS, out of 5).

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
