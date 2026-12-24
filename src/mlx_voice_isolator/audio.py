# Copyright 2026 Inworld AI / MLX port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""Audio I/O and high-quality SciPy polyphase resampling (zero torchaudio)."""

import math
import os
import secrets

import numpy as np
import soundfile as sf
from scipy import signal

SR = 48000


def resample(wav: np.ndarray, orig_freq: int, new_freq: int) -> np.ndarray:
    """Resamples 1-D or 2-D float32 audio along the last axis using Kaiser-windowed polyphase filtering."""
    if orig_freq == new_freq:
        return np.asarray(wav, dtype=np.float32)
    arr = np.asarray(wav, dtype=np.float32)
    g = math.gcd(int(orig_freq), int(new_freq))
    up = int(new_freq) // g
    down = int(orig_freq) // g
    # Kaiser beta=14.769656 matches KAISER_BEST stopband attenuation
    out = signal.resample_poly(arr, up, down, axis=-1, window=("kaiser", 14.769656459379492))
    return np.asarray(out, dtype=np.float32)


def fit_length(wav: np.ndarray, n: int) -> np.ndarray:
    """Trims the last axis to ``n`` samples or pads it with trailing zeros."""
    if wav.shape[-1] >= n:
        return wav[..., :n]
    pad_width = [(0, 0)] * (wav.ndim - 1) + [(0, n - wav.shape[-1])]
    return np.pad(wav, pad_width, mode="constant")


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Converts [T], [C, T] or [T, C] audio to a float32 array [T] in [-1, 1]."""
    x = np.asarray(audio)
    if x.dtype == np.int64:
        raise ValueError("int64 samples have no PCM scale: pass float, int16, int32 or uint8.")
    if not np.issubdtype(x.dtype, np.floating):
        info = np.iinfo(x.dtype)
        x = x.astype(np.float32)
        if info.min < 0:
            x = x / float(-info.min)
        else:
            half = (info.max + 1) / 2.0
            x = (x - half) / half
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:
        if min(x.shape) > 8:
            raise ValueError(f"Expected at most eight channels, got shape {tuple(x.shape)}.")
        x = x.mean(axis=0) if x.shape[0] <= 8 and x.shape[0] < x.shape[1] else x.mean(axis=1)
    elif x.ndim != 1:
        raise ValueError(f"Expected 1-D or 2-D audio, got shape {tuple(x.shape)}.")
    return np.ascontiguousarray(x, dtype=np.float32)


def load_audio(path: str, stereo: bool = False) -> tuple[np.ndarray, int]:
    """Reads a soundfile-readable file as mono [T] or stereo [2, T] float32 array."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if stereo:
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        elif x.shape[1] > 2:
            x = x[:, :2]
        return np.ascontiguousarray(x.T, dtype=np.float32), int(sr)
    return np.ascontiguousarray(x.mean(axis=1), dtype=np.float32), int(sr)


def create_staging_file(destination: str, prefix: str = ".partial-") -> str:
    """Creates an empty hidden file beside ``destination`` for atomic replacement."""
    folder = os.path.dirname(os.path.abspath(destination))
    os.makedirs(folder, exist_ok=True)
    suffix = os.path.splitext(destination)[1]
    for _ in range(100):
        path = os.path.join(folder, f"{prefix}{secrets.token_hex(4)}{suffix}")
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f"No free staging name beside {destination}")


def save_audio(
    path: str,
    wav: np.ndarray,
    sample_rate: int,
    subtype: str = "PCM_16",
) -> None:
    """Writes a mono [T] or multi-channel [C, T]/[T, C] waveform atomically."""
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim == 2 and y.shape[0] <= 8 and y.shape[0] < y.shape[1]:
        y = y.T
    if subtype.startswith("PCM") and y.size:
        peak = float(np.max(np.abs(y)))
        if peak > 1.0:
            y = y / peak
    tmp = create_staging_file(path)
    try:
        sf.write(tmp, y, sample_rate, subtype=subtype)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
