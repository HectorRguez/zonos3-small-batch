"""Micro-benchmarks, torch.profiler kernel breakdown, and E2E 361-passage Moby-Dick benchmark."""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path

import torch

from .batch_lm import OfflineBatchLM
from .codec_fast import FastZacDecoder
from .engine import BatchEngine, resolve_tts_artifact


class GpuMonitor:
    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.utils: list[float] = []
        self.vrams: list[float] = []
        self.powers: list[float] = []

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=2,
                ).strip()
                u, m, p = [float(x.strip()) for x in out.splitlines()[0].split(",")]
                self.utils.append(u)
                self.vrams.append(m)
                self.powers.append(p)
            except Exception:
                pass

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if not self.utils:
            return {}
        return {
            "gpu_util_mean": round(sum(self.utils) / len(self.utils), 1),
            "gpu_vram_max_mib": round(max(self.vrams), 1),
            "gpu_power_mean_w": round(sum(self.powers) / len(self.powers), 1),
        }


@torch.inference_mode()
def run_micro(args) -> dict:
    """Measure step latency, theoretical LM RT, audio-head fix, MoE modes, and full vs keep2 vocoder."""
    dev = torch.device("cuda", args.device)
    torch.cuda.set_device(dev)
    gpu_name = torch.cuda.get_device_name(dev)
    vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024**3)
    print(f"=== MICRO BENCHMARK on {gpu_name} ({vram_gib:.1f} GiB), precision={args.precision} ===", flush=True)

    artifact = resolve_tts_artifact(args.artifact, precision=args.precision, zac_variant="full")
    batch_sizes = [int(x) for x in args.batches.split(",")]
    max_b = max(batch_sizes)

    # 1. Vocoder benchmark (full_mr vs keep2_plain)
    voc_results = {}
    if not args.skip_vocoder:
        for variant in ("full", "keep2"):
            print(f"\n--- Vocoder: {variant} ---", flush=True)
            dec = FastZacDecoder.from_variant(artifact, variant=variant, device=dev)
            dec.warmup(lengths=(64, 150))
            voc_results[variant] = {"layers": list(dec.layer_counts), "timings": {}}
            for b in (1, 2, 4, 8):
                for frames in (75, 150, 256):
                    if b * frames > 2048:
                        continue
                    codes = torch.randint(0, 4096, (b, 10, frames), dtype=torch.long, device=dev)
                    with torch.cuda.stream(dec.stream):
                        _ = dec._decode_raw(codes)
                    dec.stream.synchronize()
                    a = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    iters = 5
                    with torch.cuda.stream(dec.stream):
                        a.record(dec.stream)
                        for _ in range(iters):
                            _ = dec._decode_raw(codes)
                        e.record(dec.stream)
                    dec.stream.synchronize()
                    ms = a.elapsed_time(e) / iters
                    audio_s = b * frames / 15.0
                    rtx = audio_s / (ms / 1000.0)
                    voc_results[variant]["timings"][f"B{b}_F{frames}"] = {"ms": round(ms, 2), "rt_x": round(rtx, 1)}
                    print(f"  {variant:5s} B={b} F={frames:3d} ({audio_s:4.1f}s): {ms:6.2f} ms  ({rtx:7.1f}x RT)", flush=True)
            del dec
            gc.collect()
            torch.cuda.empty_cache()

    # 2. LM decode step benchmark across batch sizes
    print(f"\n--- LM Decode Step Sweep (max_batch={max_b}, gdn={args.gdn_dtype}) ---", flush=True)
    blm = OfflineBatchLM.load(
        artifact,
        device=args.device,
        precision=args.precision,
        max_batch=max_b,
        kv_pages=max(1024, max_b * 6),
        buckets=batch_sizes,
        head_gemm_mode="cublas",
        gdn_dtype=args.gdn_dtype,
        nvfp4_cache_path=args.nvfp4_cache,
    )
    blm.warmup_and_capture(warm_prefill=True)

    # Populate each slot with 256 tokens of DIVERSE random context so all 256 MoE experts route realistically!
    from zonos3.lm import PrefillItem

    gen = torch.Generator().manual_seed(1234)
    for first in range(0, max_b, 8):
        last = min(max_b, first + 8)
        items = []
        for s in range(first, last):
            p = torch.full((256, 11), 4097, dtype=torch.long)
            p[:, 10] = torch.randint(10, 40000, (256,), generator=gen)
            items.append(PrefillItem(s, p))
        blm.lm.prefill(items)

    lm_results = {}
    diverse_tokens = torch.randint(0, 4096, (max_b, 10), dtype=torch.int64, generator=gen).to(dev)
    for b in batch_sizes:
        # Point rows 0..b-1 at real slots 0..b-1 at pos=256 with distinct audio tokens per slot
        slots = list(range(b))
        blm.dec_tokens[:b, :10] = diverse_tokens[:b]
        blm.dec_tokens[:b, 10] = 41088
        blm.dec_pos[:b] = 256
        blm.dec_seqused[:b] = 257
        blm.dec_slots[:b] = torch.tensor(slots, dtype=torch.int32, device=dev)
        blm.dec_active[:b] = 0  # freeze pos at 256 during timing
        blm.dec_done[:b] = 1
        blm.dec_pages[:b] = blm.lm.page_table_host[:b].to(dev)
        torch.cuda.synchronize(dev)

        g = blm.step_graphs[b]
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize(dev)
        times = []
        a = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        for _ in range(25):
            a.record()
            g.replay()
            e.record()
            e.synchronize()
            times.append(a.elapsed_time(e))
        med = statistics.median(times)
        rtx = b / (med / 1000.0 * 15.0)
        lm_results[str(b)] = {"ms_median": round(med, 3), "ms_min": round(min(times), 3), "lm_rt_x": round(rtx, 1)}
        print(f"  B={b:3d}: {med:6.2f} ms (min {min(times):6.2f} ms) -> {rtx:6.1f}x LM RT", flush=True)

    # 3. Audio head comparison: upstream skinny_gemm vs cuBLAS torch.mm
    head_results = {}
    print("\n--- Audio Head (40980 x 2560): skinny_gemm vs cuBLAS torch.mm ---", flush=True)
    from zonos3.kernels.linear import linear as upstream_linear

    w_audio = blm.lm.head["audio"]
    for b in [x for x in (24, 64, 128, 256) if x <= max_b]:
        h_in = torch.randn((b, 2560), dtype=torch.bfloat16, device=dev)
        out = torch.empty((b, 40980), dtype=torch.bfloat16, device=dev)
        row_res = {}
        for name, fn in (("skinny_upstream", lambda: upstream_linear(h_in, w_audio, None, out)),
                         ("cublas_mm", lambda: torch.mm(h_in, w_audio.mT, out=out))):
            for _ in range(5):
                fn()
            torch.cuda.synchronize(dev)
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(50):
                fn()
            e.record()
            e.synchronize()
            row_res[name] = round(a.elapsed_time(e) / 50.0, 3)
        head_results[str(b)] = row_res
        print(f"  B={b:3d}: upstream={row_res['skinny_upstream']:.3f} ms  cublas={row_res['cublas_mm']:.3f} ms  "
              f"({row_res['skinny_upstream']/max(1e-6, row_res['cublas_mm']):.2f}x speedup)", flush=True)

    # 4. Eager kernel profile at max_b and at 64 (to see exact bottleneck shares!)
    prof_results = {}
    from torch.profiler import ProfilerActivity, profile

    for pb in sorted({b for b in (64, 128, 256, max_b) if b in batch_sizes}):
        blm.dec_tokens[:pb, :10] = diverse_tokens[:pb]
        blm.dec_tokens[:pb, 10] = 41088
        blm.dec_pos[:pb] = 256
        blm.dec_seqused[:pb] = 257
        blm.dec_slots[:pb] = torch.arange(pb, dtype=torch.int32, device=dev)
        blm.dec_active[:pb] = 0
        blm.dec_done[:pb] = 1
        blm.dec_pages[:pb] = blm.lm.page_table_host[:pb].to(dev)
        blm._step_body(pb)
        torch.cuda.synchronize(dev)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            blm._step_body(pb)
            torch.cuda.synchronize(dev)
        totals: dict[str, float] = {}
        for ev in prof.key_averages():
            if ev.device_time_total > 0:
                k = ev.key.split("(")[0][:65]
                totals[k] = totals.get(k, 0.0) + ev.device_time_total
        tot = sum(totals.values())
        print(f"\n--- Kernel breakdown at B={pb} (total {tot/1e3:.2f} ms) ---", flush=True)
        top = []
        for k, t in sorted(totals.items(), key=lambda kv: -kv[1])[:15]:
            pct = 100.0 * t / max(1.0, tot)
            top.append({"kernel": k, "ms": round(t / 1e3, 3), "pct": round(pct, 1)})
            print(f"  {pct:5.1f}%  {t/1e3:7.3f} ms  {k}", flush=True)
        prof_results[str(pb)] = {"total_ms": round(tot / 1e3, 3), "top": top}

    res = {
        "gpu": gpu_name,
        "vram_gib": round(vram_gib, 1),
        "precision": args.precision,
        "vocoder": voc_results,
        "lm_step": lm_results,
        "audio_head": head_results,
        "profile": prof_results,
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_e2e(args) -> dict:
    """Run exact 361-passage Moby-Dick EN benchmark with Rupert voice."""
    data = json.loads(Path(args.passages_json).read_text(encoding="utf-8"))
    count = args.count or int(data["eval_count"])
    passages = data["passages"][:count]
    reqs = [{"id": f"{int(p['index']):06d}", "input": p["text"], "seed": int(p["seed"])} for p in passages]

    ref_text = args.ref_text or (
        "Current state-of-the-art on-device TTS models sacrifice cloning quality, controllability, "
        "and multilingual performance for the ability to operate in real time on weaker hardware."
    )

    print(
        f"\n=== E2E BENCHMARK: precision={args.precision} zac={args.zac} batch={args.batch} "
        f"burst={args.burst_steps} min_admit={args.min_admit} sort={args.sort_by_length} n={len(reqs)} ===",
        flush=True,
    )
    engine = BatchEngine(
        artifact=args.artifact,
        voice=str(args.ref_wav),
        ref_text=ref_text,
        language=args.language,
        precision=args.precision,
        zac_variant=args.zac,
        device=args.device,
        max_batch=args.batch,
        kv_pages=args.kv_pages,
        max_prefill_rows=args.max_prefill_rows,
        burst_steps=args.burst_steps,
        min_admit=args.min_admit,
        max_frames=args.max_new_tokens,
        moe_mode=args.moe_mode,
        gdn_dtype=args.gdn_dtype,
        nvfp4_cache_path=args.nvfp4_cache,
        voice_cache_dir=args.voice_cache_dir,
        lazy_drain=args.lazy_drain,
    )

    mon = GpuMonitor(interval_s=0.25)
    mon.start()
    done_cnt = 0

    def on_res(ev: dict) -> None:
        nonlocal done_cnt
        done_cnt += 1
        if done_cnt % 60 == 0 or done_cnt == len(reqs):
            print(f"  progress: {done_cnt}/{len(reqs)} (last={ev['id']} {ev['audio_s']:.1f}s)", flush=True)

    stats = engine.run(reqs, args.out_dir, on_result=on_res, sort_by_length=args.sort_by_length)
    gpu_stats = mon.stop()
    stats.update(gpu_stats)
    print(
        f"DONE: {stats['passages']}/{len(reqs)} passages | {stats['audio_s']:.1f}s audio in {stats['synth_s']:.2f}s "
        f"-> {stats['rt_x']:.2f}x RT (+boot: {stats['rt_x_with_boot']:.2f}x, boot={stats['boot_s']:.1f}s "
        f"[lm={stats['load_lm_s']:.1f}s cap={stats['warmup_s']:.1f}s pfx={stats['prefix_s']:.1f}s] norm={stats['norm_s']:.2f}s) | "
        f"avg_batch={stats['avg_batch']:.1f} prefill={stats['prefill_s']:.2f}s decode={stats['decode_s']:.2f}s "
        f"voc_wait={stats['voc_wait_s']:.2f}s retries={stats['retries']} | "
        f"VRAM={gpu_stats.get('gpu_vram_max_mib')} MiB util={gpu_stats.get('gpu_util_mean')}% "
        f"power={gpu_stats.get('gpu_power_mean_w')}W",
        flush=True,
    )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("micro", "e2e"), required=True)
    ap.add_argument("--artifact", default="Zyphra/ZONOS3-Small")
    ap.add_argument("--precision", choices=("nvfp4", "q8"), default="nvfp4")
    ap.add_argument("--zac", default="full")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--batches", default="16,24,32,48,64,96,128,192,256")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--kv-pages", type=int, default=None)
    ap.add_argument("--max-prefill-rows", type=int, default=8192)
    ap.add_argument("--burst-steps", type=int, default=8)
    ap.add_argument("--min-admit", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=1000)
    ap.add_argument("--moe-mode", choices=("auto", "grouped", "chunked"), default="auto")
    ap.add_argument("--gdn-dtype", choices=("fp32", "fp16", "bf16"), default="fp16")
    ap.add_argument("--nvfp4-cache", type=Path, default=None)
    ap.add_argument("--voice-cache-dir", type=Path, default=None)
    ap.add_argument("--lazy-drain", action="store_true")
    ap.add_argument("--skip-vocoder", action="store_true")
    ap.add_argument("--sort-by-length", action="store_true")
    ap.add_argument("--passages-json", type=Path, default=None)
    ap.add_argument("--ref-wav", type=Path, default=None)
    ap.add_argument("--ref-text", type=str, default=None)
    ap.add_argument("--language", type=str, default="en")
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/z3_out"))
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    if args.mode == "micro":
        run_micro(args)
    else:
        run_e2e(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
