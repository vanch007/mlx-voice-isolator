# Copyright 2026 Inworld AI / MLX port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""Pure-MLX STFT, iSTFT, and periodic Hann window matching PyTorch float32 behavior."""

import math
import mlx.core as mx


def hann_window(n_fft: int) -> mx.array:
    """Periodic Hann window of length n_fft matching torch.hann_window(n_fft, periodic=True)."""
    n = mx.arange(n_fft, dtype=mx.float32)
    return 0.5 * (1.0 - mx.cos((2.0 * math.pi / n_fft) * n))


def _pad_center(audio: mx.array, pad: int) -> mx.array:
    """Center-pads [batch, samples] with reflect (if samples > pad) or zeros."""
    samples = audio.shape[-1]
    if samples > pad:
        left = audio[:, 1 : pad + 1][:, ::-1]
        right = audio[:, samples - pad - 1 : samples - 1][:, ::-1]
        return mx.concatenate([left, audio, right], axis=-1)
    return mx.pad(audio, [(0, 0), (pad, pad)], constant_values=0.0)


def stft(
    audio: mx.array,
    n_fft: int = 2048,
    hop_length: int = 480,
    window: mx.array | None = None,
) -> mx.array:
    """Complex STFT [batch, n_bins, frames] from mono audio [batch, samples]."""
    if window is None:
        window = hann_window(n_fft)
    window = window.astype(mx.float32)
    x = audio.astype(mx.float32)
    pad = n_fft // 2
    padded = _pad_center(x, pad)
    total = padded.shape[-1]
    n_frames = 1 + (total - n_fft) // hop_length
    idx = mx.arange(n_frames)[:, None] * hop_length + mx.arange(n_fft)[None, :]
    segments = padded[:, idx] * window[None, None, :]
    spec = mx.fft.rfft(segments, n=n_fft, axis=-1)
    return spec.transpose(0, 2, 1)


def istft(
    spectrum: mx.array,
    length: int,
    n_fft: int = 2048,
    hop_length: int = 480,
    window: mx.array | None = None,
) -> mx.array:
    """Inverse STFT returning [batch, length] float32 from [batch, n_bins, frames]."""
    if window is None:
        window = hann_window(n_fft)
    window = window.astype(mx.float32)
    batch, _, n_frames = spectrum.shape
    frames_t = mx.fft.irfft(spectrum.transpose(0, 2, 1), n=n_fft, axis=-1) * window[None, None, :]
    total = (n_frames - 1) * hop_length + n_fft
    pad = n_fft // 2
    out_len = max(total, pad + length)

    idx = mx.arange(n_frames)[:, None] * hop_length + mx.arange(n_fft)[None, :]
    flat_idx = idx.reshape(-1)

    ola = mx.zeros((batch, out_len), dtype=mx.float32)
    ola = ola.at[:, flat_idx].add(frames_t.reshape(batch, -1))

    win_sq = mx.broadcast_to((window * window)[None, :], (n_frames, n_fft)).reshape(-1)
    env = mx.zeros((out_len,), dtype=mx.float32)
    env = env.at[flat_idx].add(win_sq)

    return ola[:, pad : pad + length] / mx.maximum(env[None, pad : pad + length], 1e-11)
