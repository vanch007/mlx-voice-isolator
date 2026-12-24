# Copyright 2026 Inworld AI / MLX port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""Configuration and band-splitting utilities for VoiceIsolator."""

import dataclasses
import math

TRANSFORMER = "transformer"
MAMBA = "mamba"
BLOCK_TYPES = (TRANSFORMER, MAMBA)
FOREGROUND = "foreground"
BOTH = "both"
VOCALS = "vocals"
SPEECH_POLICIES = (FOREGROUND, BOTH)
EXCLUSIVE_AXES = ("both", "time", "band")
DEFAULT_BAND_PLAN = (
    (100, 1000),
    (250, 4000),
    (500, 8000),
    (1000, 16000),
    (2000, 24000),
)
TRAINING_ONLY_FIELDS = frozenset({
    "activation_checkpointing",
    "checkpoint_every",
    "attention_backend",
    "offline_mode_prob",
    "dual_distill",
    "hint_sha256",
    "hint_bf16",
    "grid_width",
    "grid_hidden",
    "grid_kernel",
    "grid_stride",
    "grid_heads",
    "grid_qk_channels",
    "grid_output",
    "grid_normalize_input",
    "decision_head",
})

REQUIRED_VALUES = {
    "representation": "bands",
    "decoder_type": "complex_mask_residual",
    "hint_checkpoint": None,
}


@dataclasses.dataclass(frozen=True)
class VoiceIsolatorConfig:
    """Architecture of a checkpoint; always read from the checkpoint."""

    width: int = 320
    block_types: tuple[str, ...] = (
        TRANSFORMER,
        MAMBA,
        TRANSFORMER,
        MAMBA,
        TRANSFORMER,
        MAMBA,
        TRANSFORMER,
    )
    num_heads: int = 8
    n_fft: int = 2048
    hop_length: int = 480
    sample_rate: int = 48000
    band_plan: tuple[tuple[int, int], ...] = DEFAULT_BAND_PLAN
    correction_bound: float = 0.5
    chunk_seconds: float = 12.0
    overlap_seconds: float = 2.0
    exclusive_self_attention: bool = True
    exclusive_axes: str = "time"
    mamba_state: int = 16
    mamba_conv: int = 4
    mamba_expand: int = 2
    causal: bool = False
    lookahead_frames: int = 0
    lookahead_frames_choices: tuple[int, ...] = ()
    dual_mode: bool = False
    mode_film: bool = False
    attention_window_frames: int = 0
    offline_passes: int = 1
    voice_policy_knob: bool = False
    two_stem_vocals: bool = False
    vocals_gated_branch: bool = False
    vocals_refine_blocks: int = 0
    stereo_cross_channel: bool = False
    vocals_chunk_seconds: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_types", tuple(self.block_types))
        object.__setattr__(
            self, "band_plan", tuple(tuple(pair) for pair in self.band_plan)
        )
        object.__setattr__(
            self,
            "lookahead_frames_choices",
            tuple(self.lookahead_frames_choices),
        )
        if self.width < 1 or self.num_heads < 1 or self.width % (2 * self.num_heads):
            raise ValueError("width must be a positive multiple of twice num_heads.")
        if not self.block_types or any(k not in BLOCK_TYPES for k in self.block_types):
            raise ValueError(f"block_types must be drawn from {BLOCK_TYPES}.")
        if self.n_fft < 4 or self.n_fft % 2 or not (0 < self.hop_length <= self.n_fft // 2):
            raise ValueError("n_fft must be even and hop_length within (0, n_fft / 2].")
        if self.sample_rate < 1 or not self.band_plan or any(
            w < 1 or u < 1 for w, u in self.band_plan
        ):
            raise ValueError("band_plan needs positive widths and limits.")
        if not 0 < self.correction_bound < 1:
            raise ValueError("correction_bound must lie in (0, 1).")
        if (
            self.chunk_seconds * self.sample_rate < self.n_fft
            or not 0 < self.overlap_seconds <= self.chunk_seconds / 2
        ):
            raise ValueError(
                "chunk_seconds must cover one window and overlap_seconds lie in (0, chunk_seconds / 2]."
            )
        if self.exclusive_axes not in EXCLUSIVE_AXES:
            raise ValueError(f"exclusive_axes must be one of {EXCLUSIVE_AXES}.")
        if min(self.mamba_state, self.mamba_conv, self.mamba_expand) < 1:
            raise ValueError("Mamba dimensions must be positive.")
        choices = self.lookahead_frames_choices
        if list(choices) != sorted(set(choices)) or (choices and choices[0] < 0):
            raise ValueError(
                "lookahead_frames_choices must be distinct non-negative frame counts in ascending order."
            )
        if self.lookahead_frames < 0:
            raise ValueError("lookahead_frames cannot be negative.")
        if choices and self.lookahead_frames not in choices:
            raise ValueError("lookahead_frames must be one of lookahead_frames_choices.")
        if (self.lookahead_frames > 0 or choices) and not (self.causal or self.dual_mode):
            raise ValueError("A look-ahead needs a causal or dual-mode model.")
        if self.dual_mode and (self.causal or not choices):
            raise ValueError(
                "dual_mode builds a two-sided model switched per forward: leave causal off and list positions."
            )
        if self.mode_film and not choices:
            raise ValueError("mode_film needs lookahead_frames_choices.")
        if self.attention_window_frames < 0 or (self.attention_window_frames and not self.causal):
            raise ValueError("attention_window_frames needs a causal model and cannot be negative.")
        if (
            isinstance(self.offline_passes, bool)
            or not isinstance(self.offline_passes, int)
            or self.offline_passes < 1
        ):
            raise ValueError("offline_passes must be a whole number >= 1.")
        if self.offline_passes > 1 and self.causal:
            raise ValueError("offline_passes > 1 needs a two-sided or dual-mode model.")
        if self.voice_policy_knob and (self.causal or self.dual_mode or choices):
            raise ValueError("voice_policy_knob needs a two-sided model without streaming positions.")
        if self.two_stem_vocals != self.vocals_gated_branch:
            raise ValueError("two_stem_vocals and vocals_gated_branch must be set together.")
        if self.vocals_gated_branch and not self.voice_policy_knob:
            raise ValueError("The vocals branch needs voice_policy_knob.")
        if (
            isinstance(self.vocals_refine_blocks, bool)
            or not isinstance(self.vocals_refine_blocks, int)
            or self.vocals_refine_blocks < 0
        ):
            raise ValueError("vocals_refine_blocks must be a whole number >= 0.")
        if (
            self.vocals_refine_blocks or self.stereo_cross_channel or self.vocals_chunk_seconds
        ) and not self.vocals_gated_branch:
            raise ValueError("vocals_refine_blocks, stereo_cross_channel and vocals_chunk_seconds need the vocals branch.")
        if self.vocals_chunk_seconds and (
            self.vocals_chunk_seconds * self.sample_rate < self.n_fft
            or self.overlap_seconds > self.vocals_chunk_seconds / 2
        ):
            raise ValueError("vocals_chunk_seconds must cover one window and twice overlap_seconds.")

    @property
    def voice_policies(self) -> tuple[str, ...]:
        if not self.voice_policy_knob:
            return ()
        return SPEECH_POLICIES + ((VOCALS,) if self.vocals_gated_branch else ())

    @classmethod
    def from_dict(cls, raw: dict) -> "VoiceIsolatorConfig":
        """Builds config from checkpoint architecture dictionary."""
        known = {f.name for f in dataclasses.fields(cls)}
        for name, value in REQUIRED_VALUES.items():
            if raw.get(name, value) != value:
                raise ValueError(
                    f"This package implements {name}={value!r}, not {raw[name]!r}."
                )
        unknown = sorted(
            name
            for name, value in raw.items()
            if name not in known
            and name not in TRAINING_ONLY_FIELDS
            and name not in REQUIRED_VALUES
            and value not in (0, False, None, "", [], {})
        )
        if unknown:
            raise ValueError(
                f"Checkpoint config uses unimplemented fields: {unknown}."
            )
        return cls(**{name: raw[name] for name in known if name in raw})

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def band_edges(config: VoiceIsolatorConfig) -> list[tuple[int, int]]:
    """Bin ranges [start, end) of the bands, covering every bin once."""
    n_bins = config.n_fft // 2 + 1
    hz_per_bin = config.sample_rate / config.n_fft
    edges: list[tuple[int, int]] = []
    start = 0
    for width_hz, upto_hz in config.band_plan:
        width = max(1, round(width_hz / hz_per_bin))
        upto = min(n_bins, round(upto_hz / hz_per_bin))
        while start < upto:
            end = min(start + width, upto)
            edges.append((start, end))
            start = end
    if start < n_bins:
        edges.append((start, n_bins))
    return edges


def window_samples(
    chunk_seconds: float,
    overlap_seconds: float,
    sample_rate: int,
    min_samples: int = 1,
) -> tuple[int, int]:
    """Returns (chunk_samples, overlap_samples)."""
    lengths = {}
    for name, value in (("chunk_seconds", chunk_seconds), ("overlap_seconds", overlap_seconds)):
        try:
            lengths[name] = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number of seconds, not {value!r}") from None
        if not math.isfinite(lengths[name]):
            raise ValueError(f"{name} must be finite, not {value!r}")
    chunk = int(lengths["chunk_seconds"] * sample_rate)
    if chunk < min_samples:
        raise ValueError(
            f"chunk_seconds={chunk_seconds!r} is shorter than {1000 * min_samples / sample_rate:g} ms"
        )
    if lengths["overlap_seconds"] < 0:
        raise ValueError(f"overlap_seconds must not be negative, not {overlap_seconds!r}")
    return chunk, min(int(lengths["overlap_seconds"] * sample_rate), chunk // 2)
