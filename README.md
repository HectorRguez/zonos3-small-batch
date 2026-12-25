# zonos3-small-batch

[ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) is Zyphra's 61B-parameter speech model, a mixture-of-experts backbone with 3.9B parameters active per token. [Zyphra's engine](https://github.com/Zyphra/ZONOS3-Small) is built for low-latency streaming. Driven at 24 concurrent streams on an H100, it read a one-hour excerpt of Moby-Dick at 63× real time.

This repository is an offline batch engine for the same weights, built on the same kernels. A JSONL file of passages goes in and one WAV per passage comes out, all read by one narrator: audiobooks, courses, long articles, synthetic speech datasets. With the same vocoder it reads that hour at 270× (4.3× upstream), or at 301× with `keep2`, Zyphra's pruned 10-layer vocoder. An 8.7-hour excerpt runs at **625×** with `keep2`.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/throughput-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/throughput-light.svg?v=1" />
    <img alt="Real-time factor of the synthesis phase on one H100, by build and job length, for the full 80-layer and the keep2 10-layer vocoder. One-hour excerpt · 361 passages: Zyphra engine (24 streams · full vocoder): full 62.9x; 128 slots (first build · fp32 state · H100 SXM): full 211.2x, keep2 239.5x; 256 slots (first build · fp32 state · H100 SXM): full 283.3x, keep2 324.6x; 384 slots (second build · fp16 state): full 319.6x, keep2 349.5x; 384 slots (final build · fp16 state): full 269.6x, keep2 301.1x. 4.1-hour excerpt · 1,500 passages: 384 slots (second build): full 453.8x, keep2 563.1x; 512 slots (second build): keep2 573.7x; 512 slots (final build): keep2 605.9x; 640 slots (final build): full 461.9x, keep2 573.2x. 8.7-hour excerpt · 3,000 passages: 640 slots (final build): keep2 624.7x." src="assets/throughput-light.svg?v=1" width="100%" />
  </picture>
</p>

<sub>Synthesis phase only: boot and text normalization are not in these bars, and [section 6](#6-boot-and-the-whole-job) adds them back. One H100 NVL (94 GB) unless marked SXM (80 GB). The excerpts are the first 361, 1,500 and 3,000 passages of Moby-Dick, read by one cloned narrator with `nvfp4` weights. `full` is ZAC-1's 80-layer decoder, the one upstream runs. Each bar is one run. A 256-slot fp32 `full` run on the NVL came in at 152× and we did not find out why; the bar shown is the SXM run. The three builds are described under [Measurements](#measurements).</sub>

## 1. Architecture

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=1" />
    <img alt="Pipeline. On the CPU, passages are read from a JSONL file, one per line, then normalized, tokenized and sorted longest first. On the GPU, free slots are admitted by restoring the narrator prefix (KV pages and GDN state, held in GPU memory and built once per job) and prefilling only the passage text; a decode burst runs 8 fused steps over up to 640 slots without a host sync, and finished slots are refilled; the ZAC-1 vocoder decodes whole finished clips on a second CUDA stream. Back on the CPU, 8 writer threads write one PCM16 WAV file per passage as each finishes." src="assets/architecture-light.svg?v=1" width="100%" />
  </picture>
</p>

The GPU holds up to 640 slots; a slot is one passage's place in the batch. Before the first step the host normalizes the text (numbers and abbreviations written out as words), tokenizes it and sorts the queue. Admission restores the narrator prefix into free slots and prefills each passage's own text, which means running it through the model once to fill the slot's state. A decode burst then advances every live slot by 8 frames without returning to Python; a frame is 1/15 s of audio, 10 codebook tokens. When a slot reaches end-of-audio, its codes go to the ZAC-1 vocoder on a second CUDA stream and the slot is refilled from the queue. The host writes WAV files as clips finish.

The model has 48 layers. Twelve are attention layers, which keep a [KV cache](https://huggingface.co/docs/transformers/kv_cache). The other 36 are [Gated DeltaNet](https://arxiv.org/abs/2412.06464) (GDN) layers, which keep a fixed-size recurrent state. A slot's state is both.

## 2. Hundreds of slots, one narrator

Zyphra's engine already [batches continuously](https://www.usenix.org/conference/osdi22/presentation/yu). It defaults to 16 streams and is tuned for time to first audio. In our 24-stream run each frame took about 25 ms of wall clock (24 streams ÷ 15 frames/s ÷ 62.9). A 24-slot fused step of ours takes 8.2 ms on an H100 SXM, so the LM is roughly a third of that. We did not profile the rest; it is shared by streaming vocoder passes, prefills and per-stream Python.

An offline job has no first-audio deadline. The queue is known before the first step, so it can be sorted, and every passage starts with the same narrator prefix.

That prefix (reference audio and its transcript, about 130 positions for our 13 s clip) is prefilled once at boot into slot 0. Attention state is stored in KV pages of 128 positions. The prefix's full pages become read-only pages that every slot's page table points to. The partial tail page and the GDN state are copied on the device into each new slot. Upstream caches this prefix too, but in host memory, and uploads it for every request. Here it is also cached on disk, which turns 5.7 s of narrator encoding into 3 ms on the next boot.

Finished slots are evicted and refilled while the rest keep decoding. Passages are admitted 48 at a time so one wide prefill replaces dozens of narrow ones, and the queue is sorted longest first so the long passages do not decide when the job ends. CUDA graphs need fixed shapes, so live slots are compacted to the front of the batch and padded up to the next bucket of `32, 128, 256, 384, 512, 640` with entries that point at a scratch slot and a scratch KV page.

The one-hour excerpt is 361 passages. They all fit in 384 slots at once, so nothing refills and the batch only drains: 134–139 slots were live on average. The 8.7-hour excerpt kept 586 of 640 live.

With 128 slots the one-hour excerpt went from 63× to 211×, and with 256 slots to 283× (`full`, first build, H100 SXM).

## 3. The decode step as one CUDA graph

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/decode-burst-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/decode-burst-light.svg?v=1" />
    <img alt="One decode burst, as a schematic that is not to scale. Upstream: while the LM step runs on the GPU, Python prepares each stream's random numbers and sampler controls and uploads them for the sampler. The host then blocks until the sampled frame is read back, and builds and uploads the next step's inputs before the next LM step can start. zonos3-small-batch: LM trunk, audio head, sampler and bookkeeping are one CUDA graph, replayed 8 times back to back; the host reads one small status array per burst and then evicts and refills slots." src="assets/decode-burst-light.svg?v=1" width="100%" />
  </picture>
</p>

<sub>Schematic. Box widths are not timings.</sub>

Upstream's loop goes through Python on every step. It prepares each stream's random numbers and sampler controls, launches the sampler, then blocks until the sampled frame is back on the host before it can build the next step's inputs. That per-stream work does not scale to hundreds of slots, so it moved onto the device.

Each uniform is a Murmur3-finalizer hash of `(seed, step, codebook)`, computed by a one-warp-per-slot kernel, so a passage's random draws depend on its seed and not on the slot or batch it landed in. A second kernel writes the sampled frame into the next step's inputs, appends it to a GPU-resident code buffer, detects end-of-audio and advances positions. The audio still differs between slot counts and builds: the same 361 seeds produced between 3,454 s and 3,487 s of audio across runs.

One GPU kernel also had to change. The audio head projects to 40,980 logits (10 codebooks × 4,098). Upstream's fast GEMM needs an output width that is a multiple of 8. This one is not, so it fell back to a skinny kernel in 16-row chunks, and its cost grew linearly with the batch. Above 16 rows it now goes through cuBLAS: 3.12 ms → 0.26 ms at 256 slots.

The whole step is captured as one CUDA graph per bucket. A slot that finishes on step 1 of a burst idles for the other 7, but burst length made no difference at 256 slots: 4 and 8 steps measured 324.6× and 325.1×.

## 4. `GdnStep16`: half the recurrent state

The GDN state is a 128×128 matrix per head, 24 heads per layer, 36 layers. In fp32 that is 54 MiB per slot, and every decode step reads all of it and writes all of it back. At 256 slots the GDN kernel was 34.8% of the step, and the 80 GB card peaked at 73.3 GiB.

`GdnStep16` is upstream's kernel rewritten to keep the state in fp16. The dot products, the delta update and the gated RMSNorm still run in fp32 registers, and the state is rounded once on the way back out. The kernel was already bound by memory traffic, and now it moves half the bytes: 8.77 ms → 4.53 ms at 256 slots, and 54 → 27 MiB per slot.

Rounding the state on every step means the output is not bit-identical to upstream. On 361 passages the scores do not move ([section 7](#7-quality)). `--gdn-dtype fp32` switches back to upstream's kernel.

Every run here uses the `nvfp4` weights, NVIDIA's 4-bit float format for the experts, which take about 35 GiB. Upstream's 8-bit `q8` takes 24 GiB more and scores the same ([section 7](#7-quality)). The halved state is what fits 640 slots on a 94 GB card: they peaked at 82–87 GiB, and fp32 state would add 16.9.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/batch-scaling-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/batch-scaling-light.svg?v=1" />
    <img alt="LM-only real-time factor of one fused decode step against the number of slots, H100 NVL. fp32 GDN state: 64 slots 339x, 128 slots 512x, 256 slots 656x. fp16 GDN state: 64 slots 365x, 128 slots 583x, 256 slots 801x, 384 slots 887x, 512 slots 999x." src="assets/batch-scaling-light.svg?v=1" width="100%" />
  </picture>
</p>

<sub>`bench --mode micro` on an H100 NVL: every slot holds 256 tokens of random context so the MoE routes across all experts; median of 25 graph replays. LM only: no prefill, no vocoder, no host.</sub>

fp16 state wins at every size and the gap widens with the batch: 7% at 64 slots, 22% at 256. Past 256 the curve flattens: doubling to 512 slots adds 25% LM throughput. This sweep stopped at 512. End to end, 640 slots was slower than 512 on the 4.1-hour excerpt (573× vs 606×); the 8.7-hour run used 640 and was not repeated at 512.

With fp16 state and 384 slots the one-hour excerpt reached 320× (`full`, second build, NVL).

## 5. The vocoder: whole clips

Upstream's ZAC-1 decoder streams. It decodes a few frames at a time and re-synthesizes the tail of what it already sent, so that audio can leave early. `FastZacDecoder` waits for a passage to finish and decodes the whole clip once.

Clips are padded up to one of ten lengths (`64, 96, 128, 192, 256, 320, 384, 512, 768, 1024` frames; 1,024 frames is 68 s), and clips of the same padded length are decoded as one batch. Warmup runs the eight lengths up to 512 once: the first costs about 3 s and the other seven under 0.1 s each.

The decoder runs on its own CUDA stream and waits on a CUDA event for the LM stream to finish writing a clip's codes, so the two streams never synchronize through the host. Soft limiting and int16 conversion happen on the GPU, which halves the copy back to the host.

In isolation the decoder runs at 2,430× real time with `full` and 5,980× with `keep2` (8 clips of 256 frames, H100 SXM). On the 4.1-hour excerpt at 640 slots, `keep2` ran at 573× and `full` at 462×, and with `full` the LM finished 10 s before the vocoder did. `keep2` gives up 0.07 UTMOS for that ([section 7](#7-quality)).

## 6. Boot and the whole job

A batch job pays for its boot every time. On the one-hour excerpt the boot is nearly as long as the synthesis.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/boot-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/boot-light.svg?v=1" />
    <img alt="Boot time by build, in seconds, split into loading weights, capturing CUDA graphs and warming up, encoding the narrator, and other. Zyphra engine (Engine.load, timed once in our run): 61.3 s. First build (256 slots · H100 SXM): 39.5 s = load weights 23.2 + capture graphs, warm up 9.9 + encode narrator 5.7 + other 0.7. + repacked-weights cache (384 slots · narrator cached): 14.4 s = load weights 3.0 + capture graphs, warm up 10.6 + other 0.8. Final build (640 slots · narrator cached): 9.4 s = load weights 2.8 + capture graphs, warm up 5.4 + other 1.3." src="assets/boot-light.svg?v=1" width="100%" />
  </picture>
</p>

<sub>The builds were timed at different slot counts and on different GPUs, as labelled. Zyphra's 61.3 s is `Engine.load` timed once in our run, after a `q8` load in the same process. Their README quotes roughly 45 s once kernels are cached.</sub>

Upstream repacks the NVFP4 expert weights into its kernel layout on every load. Here the repacked blobs are written to disk once and read straight into GPU tensors afterwards, and the LM load went from 23.2 s to about 3 s (on two different machines). The download also skips files TTS never touches: the 2.0 GB codec encoder and the 0.8 GB teacher. `keep2` skips the 2.1 GB `full` decoder as well, but fetches the 6.1 GB ZAC-1 checkpoint once to export its own decoder from.

The first build ran a dummy prefill to warm the kernels. Building the narrator prefix does the same job, so the dummy went. The graph ladder is captured largest bucket first so the graph memory pool grows once; after the first graph the other five take 0.2 s together. `BatchEngine(lazy_drain=True)` leaves the small buckets until the batch first drains into them; with five it isn't worth turning on. Vocoder warmup moved to a background thread that runs while the main thread normalizes text.

Part of that boot time moved instead of disappearing. On the one-hour excerpt with `keep2`, boot plus normalization plus synthesis took 25.6 s in the second build and 25.6 s in the final one. Synthesis got slower (350× → 301×) while decode time held at 7.6 s and 7.5 s; the extra 1.6 s is in prefill and vocoder wait, most likely warmup that used to be counted as boot. At 512 slots on the 4.1-hour excerpt, synthesis got faster (574× → 606×) and the job got slower (45.0 s → 48.1 s), because text normalization took 15.0 s instead of 5.4 s. The final build normalized on 8 threads while the vocoder warmed up. The released code is back to one thread and has not been re-timed.

The 9.4 s is a restart on a machine that has run before, with the weights on local disk and the repacked experts, narrator prefix and compiled kernels cached. It starts at the engine constructor: Python imports (about 1.5 s) and container start are not in it. The first boot downloads about 37 GiB with `full` or 41 GiB with `keep2`, compiles kernels, repacks the experts and writes a 31 GB copy of them (54 s for the LM load alone), and takes minutes.

The whole job, per hour of audio produced:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/job-time-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/job-time-light.svg?v=1" />
    <img alt="Whole-job GPU time per hour of audio on one H100 NVL, final build, split into boot, text normalization on the CPU and synthesis, with the rental cost at 3 dollars per GPU-hour. One-hour excerpt (keep2 · 384 slots): 26.5 s = boot 9.5 + normalization 5.1 + synthesis 12.0, 2.21 cents. 4.1-hour excerpt (full · 640 slots): 13.2 s = boot 2.2 + normalization 3.2 + synthesis 7.8, 1.10 cents. 4.1-hour excerpt (keep2 · 512 slots): 11.7 s = boot 2.1 + normalization 3.7 + synthesis 5.9, 0.97 cents. 8.7-hour excerpt (keep2 · 640 slots): 10.0 s = boot 1.1 + normalization 3.2 + synthesis 5.8, 0.84 cents." src="assets/job-time-light.svg?v=1" width="100%" />
  </picture>
</p>

<sub>GPU-seconds of wall clock per hour of audio on one H100 NVL, boot on warm caches, final build. Cents assume $3 per GPU-hour. On the same scale Zyphra's engine took 120.7 s (10.06¢) on the one-hour excerpt with `full`: 61.3 s of boot and 55.2 s of synthesis, normalization included. On a longer job its boot amortizes toward 57 s per hour of audio.</sub>

The 8.7-hour excerpt took 86.9 s from engine start to the last file: 9.4 s of boot, 27.5 s of text normalization and 50.0 s of synthesis. That is 625× real time for the synthesis phase, 525× with the boot, and **359×** for the job. About 7¢ of GPU at $3 an hour.

A third of that job is the CPU normalizing text before the GPU has anything to do. The final-build runs normalized at 8–14 ms per passage; the second build took about 4 ms.

## 7. Quality

The same 361 passages with the same seeds, scored with Whisper `large-v3-turbo` (WER, CER), WavLM speaker verification (similarity to the reference clip) and UTMOS22:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/quality-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/quality-light.svg?v=1" />
    <img alt="Objective quality on 361 Moby-Dick passages. Word error rate (lower is better): Zyphra engine · q8 full · fp32 state 2.83%, Zyphra engine · nvfp4 full · fp32 state 2.90%, zonos3-small-batch full · fp32 state · 256 slots 2.86%, zonos3-small-batch full · fp16 state · 384 slots 2.89%, zonos3-small-batch keep2 · fp32 state · 256 slots 2.89%, zonos3-small-batch keep2 · fp16 state · 384 slots 2.79%. Character error rate (lower is better): Zyphra engine · q8 full · fp32 state 0.69%, Zyphra engine · nvfp4 full · fp32 state 0.65%, zonos3-small-batch full · fp32 state · 256 slots 0.69%, zonos3-small-batch full · fp16 state · 384 slots 0.68%, zonos3-small-batch keep2 · fp32 state · 256 slots 0.67%, zonos3-small-batch keep2 · fp16 state · 384 slots 0.65%. Speaker similarity (higher is better): Zyphra engine · q8 full · fp32 state 97.95, Zyphra engine · nvfp4 full · fp32 state 97.89, zonos3-small-batch full · fp32 state · 256 slots 97.91, zonos3-small-batch full · fp16 state · 384 slots 97.90, zonos3-small-batch keep2 · fp32 state · 256 slots 97.82, zonos3-small-batch keep2 · fp16 state · 384 slots 97.86. UTMOS22 (1 to 5, higher is better): Zyphra engine · q8 full · fp32 state 4.410, Zyphra engine · nvfp4 full · fp32 state 4.418, zonos3-small-batch full · fp32 state · 256 slots 4.409, zonos3-small-batch full · fp16 state · 384 slots 4.417, zonos3-small-batch keep2 · fp32 state · 256 slots 4.350, zonos3-small-batch keep2 · fp16 state · 384 slots 4.350." src="assets/quality-light.svg?v=1" width="100%" />
  </picture>
</p>

With the `full` vocoder, batching, the device-side sampler and fp16 state land inside the spread between upstream's two precisions on WER, CER and similarity, and within 0.001 of it on UTMOS. `keep2` costs about 0.07 UTMOS and up to 0.1 points of similarity. No clip in any arm exceeded 50% WER.

This covers one English book and one narrator. The scored audio came from 256- and 384-slot runs of the second build; the final build and 512- and 640-slot output were never scored. The sampler's RNG is not upstream's, so a seed does not reproduce upstream's audio.

## Measurements

Two rented machines: an H100 NVL (94 GB) and an H100 SXM (80 GB). One run per configuration, so there are no error bars. Upstream is commit `afdf4d0`, driven in-process at 24 streams with `nvfp4` and the `full` vocoder. We tried no other stream count, and it peaked at 63 GiB of the card's 94, so it had room for more. Its timed call includes text normalization; ours is timed separately.

Three builds appear in the figures. The first two admitted 16 passages at a time in 4-step bursts. The first (128 and 256 slots, fp32 state, on the SXM) ran unsorted. The second added fp16 state, the repacked-weights cache, the narrator cache and longest-first sorting. The final build moved to 8-step bursts, admitted 48 at a time on the one-hour excerpt and 64 on the longer ones (`--min-admit 64`; the CLI default is 48), and reworked the boot. The released code is the final build with text normalization back on one thread.

## Quickstart

You need an **H100 / H200** (for the full 61B checkpoint, ~80 GB disk) or an **RTX 5090 32 GB** (for the TTS-pruned 42.5B checkpoint, ~35 GB disk), Linux, and NVIDIA driver 570 or newer. Write one passage per line, with an `id` that names its output file and an optional `seed`:

```jsonl
{"id": "ch01-0001", "input": "Call me Ishmael. Some years ago, never mind how long precisely."}
{"id": "ch01-0002", "input": "\"Don't open that door!\" he whispered.", "seed": 43}
```

Build the image and run it from the directory that holds `narrator.wav` and `requests.jsonl`:

```bash
docker build -t zonos3-small-batch .

docker run --rm --gpus all \
  -v /path/to/cache:/cache \
  -v "$(pwd):/work" \
  zonos3-small-batch --voice narrator.wav --ref-text "The words spoken in narrator.wav." \
  --language en --zac keep2 --out-dir out requests.jsonl
```

`/cache` holds the weights, the repacked experts, the exported `keep2` decoder, the narrator prefix and the compiled kernels. The default is 384 slots. Use `--batch 512` or `--batch 640` on a 94 GB H100 NVL, or `--artifact HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4 --batch 64` on a 32 GB RTX 5090.

Each passage is written to `out/<id>.wav` (44.1 kHz mono PCM16) through a temp file and a rename, and a JSON line goes to stdout as it lands. The last line is the run's stats, here from the 8.7-hour excerpt:

```jsonl
{"id": "ch01-0001", "path": "out/ch01-0001.wav", "audio_s": 4.933, "samples": 217560, "sha256": "…"}
{"done": true, "stopped": false, "passages": 3000, "audio_s": 31214.0, "boot_s": 9.443, …, "norm_s": 27.53, "synth_s": 49.963, "rt_x": 624.74, "rt_x_with_boot": 525.43, …, "avg_batch": 585.5, "retries": 0, …}
```

`SIGTERM` stops admission, finishes the passages in flight and exits with `"stopped": true`. There is no resume: a rerun regenerates every file. A clip whose duration is implausible for its text is regenerated with a new seed, up to twice; no benchmark run needed it.

| Flag | Default | |
|---|---|---|
| `--artifact` | `Zyphra/ZONOS3-Small` | Hugging Face repo or local path. Use `HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4` for 32 GB GPUs (RTX 5090). |
| `--voice` | none | Narrator reference: a `.wav`, a saved `.safetensors` voice or a `.codes.npy`. Pass its transcript with `--ref-text`, as every run here did. |
| `--batch` | `384` | Slots. Use `64`–`80` on a 32 GB RTX 5090, up to `384` on 80 GB, and `512`–`640` on a 94 GB H100 NVL. |
| `--min-admit` | `48` | Passages admitted per prefill. The 4.1- and 8.7-hour runs used 64. |
| `--zac` | `full` | `full`, `keep2`, or a path to a decoder file. |
| `--precision` | `nvfp4` | `q8` is accepted (55 GiB of experts, no repack cache). None of our runs used it. |
| `--gdn-dtype` | `fp16` | `fp32` is upstream's kernel. `bf16` is also accepted. |
| `--language` | none | Language code for text normalization (`en`, `es`, …). Without it, text is not normalized. |
| `--gain-db` | none | Masters each passage on the CPU: 60 Hz high-pass, fixed gain, true-peak limiter at `--ceiling-dbtp` (−3). Not a loudness normalizer. |
| `--min-lead-in-ms` | `0` | Optional onset guard: retries clips that start with less than N ms of leading silence (e.g. `60`). |

Sampling defaults are temperature 0.75, top-k 80, top-p 0.69 and repetition penalty 2.4, each with its own flag.

Without Docker:

```bash
git clone https://github.com/HectorRguez/zonos3-small-batch.git && cd zonos3-small-batch
git clone https://github.com/Zyphra/ZONOS3-Small.git
git -C ZONOS3-Small checkout afdf4d000d1423b11fca777fa0a9ed2958ef740c   # the commit the image pins
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  -e ./ZONOS3-Small -e ".[dev]" hf_transfer

zonos3-small-batch --voice narrator.wav --ref-text "The words spoken in narrator.wav." \
  --language en --out-dir out requests.jsonl
```

The CLI keeps its caches under `~/.cache/zonos3`. From Python:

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
```

The Python defaults are not the CLI's: 128 slots, both disk caches off, no sorting. Pass them as above.

`python -m zonos3_small_batch.bench --mode micro --batches 64,128,256,384,512` reproduces the fp16 step-time sweep; add `--gdn-dtype fp32` and stop at 256 for the other line. `--mode e2e` needs `--passages-json`, `--ref-wav`, `--sort-by-length`, `--nvfp4-cache` and `--voice-cache-dir` to match the runs above. `pytest tests/` checks the CPU reference implementations of the sampler, the RNG and mastering, and needs no GPU; it does not run the GPU kernels.

## Limits

- GPU support. Hopper (`sm_90a`, H100/H200) runs the full 61B checkpoint natively via CuTe DSL (`359–625×` RT). Blackwell (`sm_120`, RTX 5090 32 GB) runs via the fused Triton/cuBLAS backend in `sm120_ops.py` with the pruned 42.5B checkpoint (`HectorRguez/ZONOS3-Small-TTS-Pruned-42B-NVFP4`, up to `179.5×` RT at `B=80`, `29.5 GiB` peak VRAM).
- VRAM. 384 slots peaked at 70–75 GiB, 512 at 77 GiB and 640 at 82–87 GiB, all on the 94 GB NVL. On an 80 GB H100 we ran up to 256 slots, with fp32 state. 384 should fit there, 512 would leave under 2 GiB, and 640 will not fit. The startup VRAM check is loose and may not stop you.
- One narrator per run, one GPU per process. A second voice is a second run; `engine.set_voice("other.wav", ref_text=...)` switches between runs without reloading the model.
- Passages up to 66.7 s. A slot that hits the 1,000-frame cap (or 5 s plus 0.3 s per character) is retried and flagged with `"stop_reason": "length"` in the JSONL event. Split long text before it reaches the JSONL.
- Short jobs don't fill the batch. At one hour of audio most slots stay empty and the boot is 36% of the job; below that it is more.

If you don't have a Hopper card, [`zonos3-mini-batch`](https://github.com/HectorRguez/zonos3-mini-batch) runs ZONOS3-Mini on a 24 GB L4 in 4.5 GB of VRAM: 364× real time, or about 350× for a 16.5-hour book with the boot. That is what this engine manages for a whole job on an H100 (359×), so Mini on an L4 is the cheaper choice when its accuracy is enough. Small is more accurate and closer to the reference voice: on these 361 passages Mini's F16 configurations score 3.1–3.6% WER and 97.0–97.8 similarity against Small's 2.8–2.9% and 97.9. Mini's UTMOS is slightly higher (4.44–4.47).

## License

MIT (see [`LICENSE`](LICENSE)). Upstream's engine and kernels are Apache-2.0, and `gdn_fast.py` is a rewrite of its GDN kernel. The model weights (`Zyphra/ZONOS3-Small`, `Zyphra/ZAC-1-hf`) carry the licenses on their model cards.
