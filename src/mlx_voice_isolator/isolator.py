# Copyright 2026 Inworld AI / MLX port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""High-level public VoiceIsolator inference API in pure MLX."""

import dataclasses
import numpy as np
import mlx.core as mx

from mlx_voice_isolator import audio as audio_lib
from mlx_voice_isolator import config as cfg_lib
from mlx_voice_isolator import model as modeling
from mlx_voice_isolator import registry
from mlx_voice_isolator import streaming
from mlx_voice_isolator import weights as weights_lib

MODES = ("offline", "streaming")
POLICIES = ("foreground", "both", "vocals")
PRECISIONS = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}
DEFAULT_PRECISION = "fp32"
STREAM_PIECE_SECONDS = 0.5
STREAM_WINDOW_FRAMES = 600
STREAM_CROSSFADE_FRAMES = 200


def _windows(window_frames: int | None, crossfade_frames: int | None, default: tuple[int, int]) -> tuple[int | None, int | None]:
    window = default[0] if window_frames is None else int(window_frames)
    if not window:
        return None, None
    crossfade = default[1] if crossfade_frames is None else int(crossfade_frames)
    if not 0 < crossfade < window:
        raise ValueError("crossfade_frames must be positive and shorter than window_frames.")
    return window, crossfade


def _passes(requested: int | None, config: cfg_lib.VoiceIsolatorConfig, mode: str) -> int:
    if requested is None:
        return config.offline_passes
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        raise ValueError(f"offline_passes must be >= 1, got {requested!r}.")
    if requested > 1 and (config.causal or mode == "streaming"):
        raise ValueError("offline_passes > 1 applies to offline mode only.")
    return requested


@dataclasses.dataclass
class _Prepared:
    a: np.ndarray
    n_in: int


class VoiceIsolator:
    """Isolates voices at 48 kHz on Apple Silicon MLX, offline or streaming."""

    def __init__(
        self,
        model: modeling.VoiceIsolatorNetwork | str = registry.REPO_ID,
        precision: str = DEFAULT_PRECISION,
        mode: str = "offline",
        lookahead_frames: int = 0,
        block_frames: int = 4,
        cache_frames: int | None = None,
        window_frames: int | None = None,
        crossfade_frames: int | None = None,
        offline_passes: int | None = None,
        policy: str | None = None,
    ) -> None:
        if precision == "auto":
            precision = "fp32"
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be 'auto' or one of {sorted(PRECISIONS)}, got {precision!r}")
        if isinstance(model, str):
            model = weights_lib.load_model(registry.resolve(model, mode))
        self.model = model
        self.precision = precision
        self.compute_dtype = PRECISIONS[precision]
        if precision != "fp32" and hasattr(self.model, "cast_compute_weights"):
            self.model.cast_compute_weights(self.compute_dtype)
            self.model.invalidate_packed()
            mx.eval(self.model.parameters())
        self.policy = policy
        if policy is not None:
            if policy not in POLICIES:
                raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}.")
            if hasattr(self.model, "set_policy"):
                self.model.set_policy(policy)
        self.offline_passes = _passes(offline_passes, self.model.config, mode)
        if block_frames < 1:
            raise ValueError("block_frames must be at least 1.")
        self.block_frames = block_frames
        if cache_frames is not None and cache_frames < 1:
            raise ValueError("cache_frames must be at least 1.")
        self.cache_frames = cache_frames
        self.window_frames, self.crossfade_frames = _windows(
            window_frames, crossfade_frames, (STREAM_WINDOW_FRAMES, STREAM_CROSSFADE_FRAMES)
        )
        self._mode: str | None = None
        self._lookahead = 0
        self.lookahead_frames = lookahead_frames
        self.mode = mode

    @classmethod
    def load(cls, model: str = registry.REPO_ID, **kwargs) -> "VoiceIsolator":
        return cls(model=model, **kwargs)

    @property
    def sample_rate(self) -> int:
        return self.model.config.sample_rate

    @property
    def frame_seconds(self) -> float:
        return self.model.config.hop_length / self.sample_rate

    @property
    def lookahead_choices(self) -> tuple[int, ...]:
        config = self.model.config
        if config.lookahead_frames_choices:
            return config.lookahead_frames_choices
        return (config.lookahead_frames,) if config.causal else ()

    @property
    def mode(self) -> str:
        return self._mode  # type: ignore[return-value]

    @mode.setter
    def mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        config = self.model.config
        if mode == "offline":
            if config.dual_mode:
                self.model.set_offline()
            elif config.causal:
                raise ValueError("This checkpoint only streams; load with mode='streaming'.")
        else:
            if not self.lookahead_choices:
                raise ValueError("This checkpoint has no streaming mode.")
            self.model.set_lookahead(self._lookahead)
        self._mode = mode

    @property
    def lookahead_frames(self) -> int:
        return self._lookahead

    @lookahead_frames.setter
    def lookahead_frames(self, frames: int) -> None:
        if self.lookahead_choices and frames not in self.lookahead_choices:
            raise ValueError(f"lookahead_frames must be one of {self.lookahead_choices}, got {frames}.")
        self._lookahead = frames
        if self._mode == "streaming":
            self.model.set_lookahead(frames)

    def _stream_render(self, inp: np.ndarray, lengths: list[int] | None = None) -> np.ndarray:
        session = self.stream(lengths=lengths)
        piece = int(STREAM_PIECE_SECONDS * self.sample_rate)
        pieces = [session.push(inp[:, i : i + piece]) for i in range(0, inp.shape[1], piece)]
        pieces.append(session.flush())
        return np.concatenate(pieces, axis=1)

    def _prepare(self, audio: np.ndarray, sample_rate: int) -> _Prepared:
        x = audio_lib.to_mono(audio)
        if not x.size:
            raise ValueError("The audio is empty: there is nothing to isolate.")
        if not np.isfinite(x).all():
            raise ValueError("The audio contains NaN or infinite samples.")
        a = audio_lib.resample(x, sample_rate, self.sample_rate)
        return _Prepared(a=a, n_in=x.shape[-1])

    def _finish(self, y: np.ndarray, p: _Prepared, sample_rate: int, output_sample_rate: int | None) -> np.ndarray:
        y = audio_lib.fit_length(np.asarray(y, dtype=np.float32), p.a.shape[-1])
        out_sr = output_sample_rate or sample_rate
        y = audio_lib.resample(y, self.sample_rate, out_sr)
        if out_sr == sample_rate:
            y = audio_lib.fit_length(y, p.n_in)
        return np.asarray(y, dtype=np.float32)

    def isolate(
        self,
        audio: np.ndarray,
        sample_rate: int,
        output_sample_rate: int | None = None,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
    ) -> np.ndarray:
        p = self._prepare(audio, sample_rate)
        if self._mode == "streaming":
            y = self._stream_render(p.a[None, :])[0]
        else:
            out_mx = self.model.enhance(
                mx.array(p.a, dtype=mx.float32),
                chunk_seconds=chunk_seconds,
                overlap_seconds=overlap_seconds,
                compute_dtype=self.compute_dtype,
            )
            for _ in range(self.offline_passes - 1):
                out_mx = self.model.enhance(
                    out_mx,
                    chunk_seconds=chunk_seconds,
                    overlap_seconds=overlap_seconds,
                    compute_dtype=self.compute_dtype,
                )
            mx.eval(out_mx)
            y = np.asarray(out_mx, dtype=np.float32)
        return self._finish(y, p, sample_rate, output_sample_rate)

    def separate(
        self,
        audio: np.ndarray,
        sample_rate: int,
        output_sample_rate: int | None = None,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """2-stem separation (mono or stereo [2, T]/[T, 2]) for v1.5 vocals/accompaniment."""
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim == 1:
            x = np.stack([x, x], axis=0)
        elif x.ndim == 2 and x.shape[0] > x.shape[1] and x.shape[1] <= 8:
            x = x.T
        if x.shape[0] == 1:
            x = np.repeat(x, 2, axis=0)
        elif x.shape[0] > 2:
            x = x[:2]
        n_in = x.shape[-1]
        a = audio_lib.resample(x, sample_rate, self.sample_rate)
        inp_mx = mx.array(a[None, :, :], dtype=mx.float32)
        v_mx, r_mx = self.model.separate(
            inp_mx,
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
            compute_dtype=self.compute_dtype,
        )
        mx.eval(v_mx, r_mx)
        out_sr = output_sample_rate or sample_rate
        v_out = audio_lib.resample(audio_lib.fit_length(np.asarray(v_mx[0], dtype=np.float32), a.shape[-1]), self.sample_rate, out_sr)
        r_out = audio_lib.resample(audio_lib.fit_length(np.asarray(r_mx[0], dtype=np.float32), a.shape[-1]), self.sample_rate, out_sr)
        if out_sr == sample_rate:
            v_out = audio_lib.fit_length(v_out, n_in)
            r_out = audio_lib.fit_length(r_out, n_in)
        return np.asarray(v_out, dtype=np.float32), np.asarray(r_out, dtype=np.float32)

    def isolate_with_residual(
        self,
        audio: np.ndarray,
        sample_rate: int,
        output_sample_rate: int | None = None,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (input_at_out_sr, isolated_voice, residual_noise)."""
        if self.policy == "vocals":
            v_out, r_out = self.separate(
                audio,
                sample_rate,
                output_sample_rate=output_sample_rate,
                chunk_seconds=chunk_seconds,
                overlap_seconds=overlap_seconds,
            )
            return np.asarray(audio, dtype=np.float32), v_out, r_out
        p = self._prepare(audio, sample_rate)
        voice_48k = self.isolate(
            p.a,
            self.sample_rate,
            output_sample_rate=self.sample_rate,
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
        )
        res_48k = p.a - voice_48k
        out_sr = output_sample_rate or sample_rate
        inp_out = self._finish(p.a, p, sample_rate, out_sr)
        voice_out = self._finish(voice_48k, p, sample_rate, out_sr)
        res_out = self._finish(res_48k, p, sample_rate, out_sr)
        return inp_out, voice_out, res_out

    def stream(
        self,
        block_frames: int | None = None,
        cache_frames: int | None = None,
        lengths: list[int] | None = None,
        window_frames: int | None = None,
        crossfade_frames: int | None = None,
    ) -> streaming.Stream:
        if self._mode != "streaming":
            raise RuntimeError("stream() needs mode='streaming'.")
        window, crossfade = _windows(
            window_frames,
            crossfade_frames,
            (self.window_frames or 0, self.crossfade_frames or STREAM_CROSSFADE_FRAMES),
        )
        return streaming.Stream(
            self.model,
            block_frames=block_frames or self.block_frames,
            cache_frames=cache_frames or self.cache_frames,
            compute_dtype=self.compute_dtype,
            lengths=lengths,
            window_frames=window,
            crossfade_frames=crossfade,
        )
