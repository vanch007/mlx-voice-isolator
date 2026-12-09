#!/usr/bin/env python3
"""Benchmark pure-MLX VoiceIsolator (offline & realtime streaming) on Apple Silicon."""

import json
import pathlib
import subprocess
import time

import mlx.core as mx
import numpy as np

from mlx_voice_isolator import audio as audio_lib
from mlx_voice_isolator import VoiceIsolator

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "outputs" / "benchmark_m3max.json"


def chip_name() -> str:
    return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()


def bench_offline(model_path: str, precision: str, wav: np.ndarray, sr: int, runs: int = 3) -> dict:
    t0 = time.perf_counter()
    vi = VoiceIsolator.load(model_path, mode="offline", precision=precision)
    load_s = time.perf_counter() - t0
    dur = len(wav) / sr

    # Warmup
    _ = vi.isolate(wav, sr)
    mx.reset_peak_memory()

    times = []
    for _ in range(runs):
        t1 = time.perf_counter()
        _ = vi.isolate(wav, sr)
        times.append(time.perf_counter() - t1)

    peak_gb = mx.get_peak_memory() / 1e9
    med = float(np.median(times))
    rtf = med / dur
    return {
        "mode": "offline",
        "precision": precision,
        "audio_seconds": dur,
        "load_seconds": round(load_s, 3),
        "median_infer_seconds": round(med, 4),
        "rtf": round(rtf, 5),
        "realtime_x": round(1.0 / rtf, 2),
        "peak_memory_gb": round(peak_gb, 3),
    }


def bench_streaming(model_path: str, precision: str, wav: np.ndarray, sr: int, block_frames: int = 4) -> dict:
    t0 = time.perf_counter()
    vi = VoiceIsolator.load(
        model_path,
        mode="streaming",
        precision=precision,
        lookahead_frames=2,
        block_frames=block_frames,
    )
    load_s = time.perf_counter() - t0
    dur = len(wav) / sr

    # Warmup
    _ = vi.isolate(wav[: sr * 2], sr)
    mx.reset_peak_memory()

    chunk_samples = block_frames * 480  # 40ms per block at 48kHz
    st = vi.stream(block_frames=block_frames)
    block_times = []
    t_all = time.perf_counter()
    for i in range(0, len(wav), chunk_samples):
        tb = time.perf_counter()
        _ = st.push(wav[i : i + chunk_samples])
        block_times.append((time.perf_counter() - tb) * 1000.0)
    _ = st.flush()
    total_s = time.perf_counter() - t_all
    peak_gb = mx.get_peak_memory() / 1e9
    rtf = total_s / dur
    return {
        "mode": "streaming",
        "precision": precision,
        "lookahead_frames": 2,
        "block_frames": block_frames,
        "block_audio_ms": block_frames * 10.0,
        "algorithmic_latency_ms": round(st.latency_seconds * 1000.0, 2),
        "audio_seconds": dur,
        "load_seconds": round(load_s, 3),
        "total_infer_seconds": round(total_s, 4),
        "median_block_ms": round(float(np.median(block_times)), 2),
        "p95_block_ms": round(float(np.percentile(block_times, 95)), 2),
        "rtf": round(rtf, 5),
        "realtime_x": round(1.0 / rtf, 2),
        "peak_memory_gb": round(peak_gb, 3),
    }


def main() -> None:
    wav_3s, sr = audio_lib.load_audio(str(ROOT / "tests" / "fixtures" / "offline_3s" / "input.wav"))
    wav_11s, _ = audio_lib.load_audio(str(ROOT / "tests" / "fixtures" / "offline_11s" / "input.wav"))

    results = {
        "device": chip_name(),
        "mlx_version": mx.__version__,
        "benchmarks": [
            bench_offline(str(ROOT / "models" / "denoiser.safetensors"), "fp32", wav_3s, sr),
            bench_offline(str(ROOT / "models" / "denoiser.safetensors"), "bf16", wav_3s, sr),
            bench_offline(str(ROOT / "models" / "denoiser.safetensors"), "fp32", wav_11s, sr),
            bench_offline(str(ROOT / "models" / "denoiser.safetensors"), "bf16", wav_11s, sr),
            bench_streaming(str(ROOT / "models" / "denoiser_realtime.safetensors"), "fp32", wav_11s, sr),
            bench_streaming(str(ROOT / "models" / "denoiser_realtime.safetensors"), "bf16", wav_11s, sr),
        ],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
