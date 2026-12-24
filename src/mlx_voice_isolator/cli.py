# Copyright 2026 Inworld AI / MLX port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""CLI entrypoint for pure-MLX Voice Isolator."""

import argparse
import pathlib
import time

import mlx.core as mx

from mlx_voice_isolator import audio as audio_lib
from mlx_voice_isolator import isolator as isolator_lib
from mlx_voice_isolator import registry


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mlx-voice-isolate",
        description="Isolate speech at 48 kHz on Apple Silicon MLX (zero PyTorch).",
    )
    parser.add_argument("input", help="Input audio file path (.wav, .flac, .ogg, etc.)")
    parser.add_argument("-o", "--output", required=True, help="Output isolated voice path")
    parser.add_argument("--residual", default=None, help="Optional output path for extracted noise residual")
    parser.add_argument(
        "-m",
        "--model",
        default=registry.REPO_ID,
        help="Model name, hf:// spec, or local .safetensors path",
    )
    parser.add_argument("--mode", default="offline", choices=isolator_lib.MODES)
    parser.add_argument("--policy", default=None, choices=isolator_lib.POLICIES, help="v1.5 policy: foreground, both, or vocals (stereo 2-stem)")
    parser.add_argument("--precision", default="fp32", choices=sorted(isolator_lib.PRECISIONS))
    parser.add_argument("--lookahead", type=int, default=2, help="Lookahead frames in streaming mode (0, 2, 4)")
    parser.add_argument("--subtype", default="PCM_16", choices=("PCM_16", "PCM_24", "FLOAT"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    vi = isolator_lib.VoiceIsolator.load(
        args.model,
        mode=args.mode,
        precision=args.precision,
        policy=args.policy,
        lookahead_frames=args.lookahead if args.mode == "streaming" else 0,
    )
    load_s = time.perf_counter() - t0

    is_stereo = args.policy == "vocals"
    wav, sr = audio_lib.load_audio(args.input, stereo=is_stereo)
    dur_s = wav.shape[-1] / sr

    mx.reset_peak_memory()
    t1 = time.perf_counter()
    if is_stereo:
        voice, residual = vi.separate(wav, sr)
        if not args.residual:
            residual = None
    elif args.residual:
        _, voice, residual = vi.isolate_with_residual(wav, sr)
    else:
        voice = vi.isolate(wav, sr)
        residual = None
    infer_s = time.perf_counter() - t1
    peak_gb = mx.get_peak_memory() / 1e9

    pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    audio_lib.save_audio(args.output, voice, sr, subtype=args.subtype)
    if residual is not None:
        pathlib.Path(args.residual).parent.mkdir(parents=True, exist_ok=True)
        audio_lib.save_audio(args.residual, residual, sr, subtype=args.subtype)

    rtf = infer_s / max(dur_s, 1e-6)
    print(
        f"[mlx-voice-isolate] mode={args.mode} precision={args.precision} "
        f"audio={dur_s:.2f}s load={load_s:.2f}s infer={infer_s:.3f}s "
        f"RTF={rtf:.4f} ({1.0/max(rtf, 1e-6):.1f}x realtime) peak_mem={peak_gb:.3f} GB"
    )


if __name__ == "__main__":
    main()
