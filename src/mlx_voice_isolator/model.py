# Copyright 2026 Inworld AI / MLX v1.5 port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""Pure-MLX VoiceIsolatorNetwork supporting v1 and v1.5 (policies, vocals branch, stereo)."""

import math
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from mlx_voice_isolator import config as cfg_lib
from mlx_voice_isolator import dsp
from mlx_voice_isolator import scan

TRANSFORMER = cfg_lib.TRANSFORMER
MAMBA = cfg_lib.MAMBA
VOCALS = cfg_lib.VOCALS


def rope_tables(frames: int, head_dim: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    half = head_dim // 2
    inv = mx.power(10000.0, -mx.arange(0, half, dtype=mx.float32) / float(half))
    pos = mx.arange(frames, dtype=mx.float32)
    angles = pos[:, None] * inv[None, :]
    return mx.cos(angles).astype(dtype), mx.sin(angles).astype(dtype)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return mx.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def exclusive(output: mx.array, value: mx.array) -> mx.array:
    o32 = output.astype(mx.float32)
    v32 = value.astype(mx.float32)
    num = (o32 * v32).sum(axis=-1, keepdims=True)
    den = mx.maximum((v32 * v32).sum(axis=-1, keepdims=True), 1e-6)
    return (o32 - (num / den) * v32).astype(output.dtype)


def bounded_correction(raw: mx.array, reference_abs: mx.array, bound: float) -> mx.array:
    components = mx.tanh(raw.astype(mx.float32))
    norm = mx.maximum(mx.sqrt((components * components).sum(axis=-1, keepdims=True)), 1.0)
    return (components / norm) * (bound * reference_abs[..., None])


def window_mask(frames: int, window: int) -> mx.array:
    positions = mx.arange(frames)
    lag = positions[:, None] - positions[None, :]
    return (lag >= 0) & (lag < window)


def _sdpa(query: mx.array, key: mx.array, value: mx.array, mask=None) -> mx.array:
    scale = 1.0 / math.sqrt(query.shape[-1])
    return mx.fast.scaled_dot_product_attention(query, key, value, scale=scale, mask=mask)


class _TimeAttention(nn.Module):
    def __init__(self, width: int, num_heads: int, exclusive_attention: bool, window: int = 0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.exclusive = exclusive_attention
        self.window = window
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def __call__(self, x: mx.array, causal: bool) -> mx.array:
        batch, frames, width = x.shape
        qkv = self.qkv(x).reshape(batch, frames, 3, self.num_heads, self.head_dim)
        qkv = qkv.transpose(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        cos, sin = rope_tables(frames, self.head_dim, query.dtype)
        query = apply_rope(query, cos, sin)
        key = apply_rope(key, cos, sin)
        if causal and 0 < self.window < frames:
            mask = window_mask(frames, self.window)
        elif causal:
            mask = "causal"
        else:
            mask = None
        output = _sdpa(query, key, value, mask=mask)
        if self.exclusive:
            output = exclusive(output, value)
        output = output.transpose(0, 2, 1, 3).reshape(batch, frames, width)
        return self.proj(output)


class _TimeBlock(nn.Module):
    def __init__(self, config: cfg_lib.VoiceIsolatorConfig, exclusive_attention: bool) -> None:
        super().__init__()
        width = config.width
        self.norm1 = nn.LayerNorm(width)
        self.attn = _TimeAttention(width, config.num_heads, exclusive_attention, config.attention_window_frames)
        self.norm2 = nn.LayerNorm(width)
        self.ffn_0 = nn.Linear(width, 4 * width)
        self.ffn_3 = nn.Linear(4 * width, width)

    def __call__(self, x: mx.array, causal: bool) -> mx.array:
        x = x + self.attn(self.norm1(x), causal)
        return x + self.ffn_3(nn.gelu(self.ffn_0(self.norm2(x))))


class _MultiheadSelfAttention(nn.Module):
    def __init__(self, width: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.in_proj_weight = mx.zeros((3 * width, width), dtype=mx.float32)
        self.in_proj_bias = mx.zeros((3 * width,), dtype=mx.float32)
        self.out_proj = nn.Linear(width, width)


class _BandTransformer(nn.Module):
    def __init__(self, config: cfg_lib.VoiceIsolatorConfig, exclusive_attention: bool) -> None:
        super().__init__()
        width = config.width
        self.exclusive = exclusive_attention
        self.self_attn = _MultiheadSelfAttention(width, config.num_heads)
        self.linear1 = nn.Linear(width, 4 * width)
        self.linear2 = nn.Linear(4 * width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)

    def __call__(self, x: mx.array) -> mx.array:
        batch, bands, width = x.shape
        heads = self.self_attn.num_heads
        head_dim = width // heads
        normed = self.norm1(x)
        qkv = normed @ self.self_attn.in_proj_weight.astype(normed.dtype).T + self.self_attn.in_proj_bias.astype(normed.dtype)
        qkv = qkv.reshape(batch, bands, 3, heads, head_dim).transpose(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        output = _sdpa(query, key, value, mask=None)
        if self.exclusive:
            output = exclusive(output, value)
        proj = self.self_attn.out_proj(output.transpose(0, 2, 1, 3).reshape(batch, bands, width))
        x = x + proj
        return x + self.linear2(nn.gelu(self.linear1(self.norm2(x))))


class DualPathAttention(nn.Module):
    def __init__(self, config: cfg_lib.VoiceIsolatorConfig) -> None:
        super().__init__()
        on_time = config.exclusive_self_attention and config.exclusive_axes in ("both", "time")
        on_band = config.exclusive_self_attention and config.exclusive_axes in ("both", "band")
        self.time_transformer = _TimeBlock(config, on_time)
        self.band_transformer = _BandTransformer(config, on_band)

    def __call__(self, x: mx.array, causal: bool) -> mx.array:
        batch, bands, frames, width = x.shape
        x = self.time_transformer(x.reshape(batch * bands, frames, width), causal)
        x = x.reshape(batch, bands, frames, width).transpose(0, 2, 1, 3)
        x = self.band_transformer(x.reshape(batch * frames, bands, width))
        return x.reshape(batch, frames, bands, width).transpose(0, 2, 1, 3)


class _DepthwiseCausalConv1d(nn.Module):
    def __init__(self, inner: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.weight = mx.zeros((inner, 1, kernel_size), dtype=mx.float32)
        self.bias = mx.zeros((inner,), dtype=mx.float32)


class Mamba(nn.Module):
    def __init__(self, width: int, state: int, convolution: int, expand: int) -> None:
        super().__init__()
        inner = expand * width
        self.d_state = state
        self.dt_rank = math.ceil(width / 16)
        self.conv_kernel = convolution
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        self.conv1d = _DepthwiseCausalConv1d(inner, convolution)
        self.x_proj = nn.Linear(inner, self.dt_rank + 2 * state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, inner)
        self.A_log = mx.log(mx.repeat(mx.arange(1, state + 1, dtype=mx.float32)[None, :], inner, axis=0))
        self.D = mx.ones((inner,), dtype=mx.float32)
        self.out_proj = nn.Linear(inner, width, bias=False)

    def __call__(self, x: mx.array, state: tuple[mx.array, mx.array] | None = None):
        batch, frames, _ = x.shape
        xz = self.in_proj(x)
        u, z = mx.split(xz, 2, axis=-1)
        needed = self.conv_kernel - 1
        if state is None:
            prev = mx.zeros((batch, needed, u.shape[-1]), dtype=u.dtype)
        else:
            prev = state[0].transpose(0, 2, 1).astype(u.dtype)
        src = mx.concatenate([prev, u], axis=1)
        tail = src[:, src.shape[1] - needed :, :].transpose(0, 2, 1)

        w = self.conv1d.weight[:, 0, :].astype(u.dtype)
        acc = self.conv1d.bias.astype(u.dtype)[None, None, :]
        for k in range(self.conv_kernel):
            acc = acc + src[:, k : k + frames, :] * w[:, k][None, None, :]
        u_conv = nn.silu(acc)

        proj = self.x_proj(u_conv)
        dt = proj[..., : self.dt_rank]
        b = proj[..., self.dt_rank : self.dt_rank + self.d_state]
        c = proj[..., self.dt_rank + self.d_state :]

        delta_pre = dt.astype(mx.float32) @ self.dt_proj.weight.astype(mx.float32).T + self.dt_proj.bias.astype(mx.float32)
        delta = nn.softplus(delta_pre)
        a = -mx.exp(self.A_log.astype(mx.float32))
        y, ssm = scan.selective_scan(
            u_conv, delta, a, b, c, self.D, z=z, state=None if state is None else state[1]
        )
        return self.out_proj(y.astype(xz.dtype)), (tail, ssm)


class BidirectionalMamba(nn.Module):
    def __init__(self, width: int, state: int, convolution: int, expand: int, causal: bool) -> None:
        super().__init__()
        self.causal = causal
        self.forward_blocks = Mamba(width, state, convolution, expand)
        self.backward_blocks = None if causal else Mamba(width, state, convolution, expand)
        self.output_proj = nn.Linear(width if causal else 2 * width, width)
        self.norm = nn.LayerNorm(width)

    def __call__(self, x: mx.array, causal: bool = False) -> mx.array:
        forward, _ = self.forward_blocks(x)
        if self.causal:
            return self.norm(self.output_proj(forward + x))
        if causal:
            return self.norm(self.output_proj(mx.concatenate([forward + x, mx.zeros_like(x)], axis=-1)))
        backward, _ = self.backward_blocks(x[:, ::-1, :])
        return self.norm(self.output_proj(mx.concatenate([forward + x, backward[:, ::-1, :] + x], axis=-1)))


class DualPathMamba(nn.Module):
    def __init__(self, config: cfg_lib.VoiceIsolatorConfig) -> None:
        super().__init__()
        args = (config.width, config.mamba_state, config.mamba_conv, config.mamba_expand)
        self.time_mamba = BidirectionalMamba(*args, causal=config.causal)
        self.freq_mamba = BidirectionalMamba(*args, causal=False)

    def __call__(self, x: mx.array, causal: bool) -> mx.array:
        batch, bands, frames, width = x.shape
        time = x.reshape(batch * bands, frames, width)
        time = time + self.time_mamba(time, causal)
        freq = time.reshape(batch, bands, frames, width).transpose(0, 2, 1, 3)
        freq = freq.reshape(batch * frames, bands, width)
        freq = freq + self.freq_mamba(freq)
        return freq.reshape(batch, frames, bands, width).transpose(0, 2, 1, 3)


class _VocalsAdapter(nn.Module):
    def __init__(self, width: int, expansion: int = 2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * expansion)
        self.fc2 = nn.Linear(width * expansion, width)

    def __call__(self, features: mx.array) -> mx.array:
        return features + self.fc2(nn.gelu(self.fc1(self.norm(features))))


class _StereoAdapter(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(2 * width)
        self.proj = nn.Linear(2 * width, width)

    def __call__(self, features: mx.array) -> mx.array:
        rows, bands, frames, width = features.shape
        pairs = features.reshape(rows // 2, 2, bands, frames, width)
        left, right = pairs[:, 0], pairs[:, 1]
        to_left = self.proj(self.norm(mx.concatenate([left, right - left], axis=-1)))
        to_right = self.proj(self.norm(mx.concatenate([right, left - right], axis=-1)))
        return mx.stack([left + to_left, right + to_right], axis=1).reshape(rows, bands, frames, width)


class _BandEncoder(nn.Module):
    def __init__(self, in_dim: int, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.linear = nn.Linear(in_dim, width)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear(self.norm(x))


class _BandHead(nn.Module):
    def __init__(self, width: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, out_dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(self.norm(x))))


class _Decoder(nn.Module):
    def __init__(self, width: int, edges: list[tuple[int, int]]) -> None:
        super().__init__()
        self.edges = edges
        self.condition = nn.Linear(2, 2 * width)
        self.heads = [_BandHead(width, 4 * (end - start)) for start, end in edges]


class _PackedDecoder:
    def __init__(self, decoder: _Decoder, edges: list[tuple[int, int]], width: int, outputs: int, keep: mx.array) -> None:
        bands = len(edges)
        self.bands = bands
        self.keep = keep
        self.condition = decoder.condition
        head_nw, head_nb, head_w, head_b = [], [], [], []
        out_w = np.zeros((bands, width, outputs), dtype=np.float32)
        out_b = np.zeros((bands, 1, outputs), dtype=np.float32)
        for band, head in enumerate(decoder.heads):
            head_nw.append(head.norm.weight.astype(mx.float32))
            head_nb.append(head.norm.bias.astype(mx.float32))
            head_w.append(head.fc1.weight.astype(mx.float32).T)
            head_b.append(head.fc1.bias.astype(mx.float32))
            out_d = head.fc2.weight.shape[0]
            out_w[band, :, :out_d] = np.asarray(head.fc2.weight.astype(mx.float32)).T
            out_b[band, 0, :out_d] = np.asarray(head.fc2.bias.astype(mx.float32))
        self.head_eps = 1e-5
        self.head_norm_weight = mx.stack(head_nw, axis=0)[:, None, :]
        self.head_norm_bias = mx.stack(head_nb, axis=0)[:, None, :]
        self.head_weight = mx.stack(head_w, axis=0)
        self.head_bias = mx.stack(head_b, axis=0)[:, None, :]
        self.out_weight = mx.array(out_w)
        self.out_bias = mx.array(out_b)
        self._controls = mx.array([1.0, 0.0], dtype=mx.float32)

    def __call__(self, features: mx.array) -> mx.array:
        batch, bands, frames, width = features.shape
        dtype = features.dtype
        cond = self.condition(self._controls.astype(self.condition.weight.dtype)).astype(dtype)
        scale, shift = mx.split(cond, 2, axis=-1)
        x = (features * (1.0 + scale) + shift).transpose(1, 0, 2, 3).reshape(bands, batch * frames, width)
        x = mx.fast.layer_norm(x, None, None, self.head_eps)
        x = x * self.head_norm_weight.astype(dtype) + self.head_norm_bias.astype(dtype)
        x = nn.gelu(mx.matmul(x, self.head_weight.astype(dtype)) + self.head_bias.astype(dtype))
        x = mx.matmul(x, self.out_weight.astype(dtype)) + self.out_bias.astype(dtype)
        x = x.transpose(1, 0, 2).reshape(batch * frames, -1)[:, self.keep]
        return x.astype(mx.float32).reshape(batch, frames, -1, 4).transpose(0, 2, 1, 3)


class PackedBands:
    def __init__(self, model: "VoiceIsolatorNetwork") -> None:
        edges = model.edges
        widths = [end - start for start, end in edges]
        inputs, outputs = 2 * max(widths), 4 * max(widths)
        bins = edges[-1][1]
        self.bands = len(edges)

        gather = np.full((self.bands, inputs), 2 * bins, dtype=np.int32)
        valid = np.zeros((self.bands, inputs), dtype=np.float32)
        keep_parts = []
        for band, (start, end) in enumerate(edges):
            w = end - start
            gather[band, : 2 * w] = np.arange(2 * start, 2 * end, dtype=np.int32)
            valid[band, : 2 * w] = 1.0
            keep_parts.append(band * outputs + np.arange(4 * w, dtype=np.int32))

        self.gather = mx.array(gather)
        self.valid = mx.array(valid)
        self.counts = mx.array([2.0 * w for w in widths], dtype=mx.float32)[:, None]
        self.keep = mx.array(np.concatenate(keep_parts))

        enc_nw = np.zeros((self.bands, inputs), dtype=np.float32)
        enc_nb = np.zeros((self.bands, inputs), dtype=np.float32)
        enc_w = np.zeros((self.bands, inputs, model.config.width), dtype=np.float32)
        enc_b = np.zeros((self.bands, 1, model.config.width), dtype=np.float32)
        for band, enc in enumerate(model.encoders):
            in_d = enc.norm.weight.shape[0]
            enc_nw[band, :in_d] = np.asarray(enc.norm.weight.astype(mx.float32))
            enc_nb[band, :in_d] = np.asarray(enc.norm.bias.astype(mx.float32))
            enc_w[band, :in_d, :] = np.asarray(enc.linear.weight.astype(mx.float32)).T
            enc_b[band, 0, :] = np.asarray(enc.linear.bias.astype(mx.float32))

        self.encoder_eps = 1e-5
        self.encoder_norm_weight = mx.array(enc_nw)
        self.encoder_norm_bias = mx.array(enc_nb)
        self.encoder_weight = mx.array(enc_w)
        self.encoder_bias = mx.array(enc_b)

        self.denoise_dec = _PackedDecoder(model.denoise_decoder, edges, model.config.width, outputs, self.keep)
        if model.config.vocals_gated_branch:
            self.vocals_dec = _PackedDecoder(model.vocals_decoder, edges, model.config.width, outputs, self.keep)
            self.accompaniment_dec = _PackedDecoder(
                model.accompaniment_decoder, edges, model.config.width, outputs, self.keep
            )
        else:
            self.vocals_dec = None
            self.accompaniment_dec = None

    def encode(self, model: "VoiceIsolatorNetwork", spectrum: mx.array, dtype: mx.Dtype) -> mx.array:
        batch, bins, frames = spectrum.shape
        re_im = mx.stack([spectrum.real, spectrum.imag], axis=-1)
        comp = re_im.transpose(0, 2, 1, 3).reshape(batch * frames, 2 * bins)
        comp = mx.pad(comp, [(0, 0), (0, 1)], constant_values=0.0)
        x = comp[:, self.gather].transpose(1, 0, 2)
        mean = x.sum(axis=-1, keepdims=True) / self.counts[:, None, :]
        centered = (x - mean) * self.valid[:, None, :]
        var = (centered * centered).sum(axis=-1, keepdims=True) / self.counts[:, None, :]
        x = centered * mx.rsqrt(var + self.encoder_eps)
        x = x * self.encoder_norm_weight[:, None, :] + self.encoder_norm_bias[:, None, :]
        x = mx.matmul(x.astype(dtype), self.encoder_weight.astype(dtype)) + self.encoder_bias.astype(dtype)
        features = x.reshape(self.bands, batch, frames, -1).transpose(1, 0, 2, 3)
        features = features + model.band_embedding.astype(dtype)[None, :, None, :]
        if model.config.lookahead_frames_choices:
            la = model.lookahead_embedding(mx.array(model._lookahead_index_val)).astype(dtype)
            features = features + la[None, None, None, :]
        if model.config.voice_policy_knob:
            features = features + model.policy_row().astype(dtype)[None, None, None, :]
        return features


def read_ahead(raw: mx.array, frames: int) -> mx.array:
    total = raw.shape[2]
    index = mx.minimum(mx.arange(total) + frames, total - 1)
    return raw[:, :, index, :]


class VoiceIsolatorNetwork(nn.Module):
    def __init__(self, config: cfg_lib.VoiceIsolatorConfig) -> None:
        super().__init__()
        self.config = config
        self.edges = cfg_lib.band_edges(config)
        self.encoders = [_BandEncoder(2 * (end - start), config.width) for start, end in self.edges]
        self.band_embedding = mx.zeros((len(self.edges), config.width), dtype=mx.float32)

        choices = config.lookahead_frames_choices
        self._lookahead_index_val = 0
        if choices:
            positions = len(choices) + (1 if config.dual_mode else 0)
            self.lookahead_embedding = nn.Embedding(positions, config.width)
            self._lookahead_index_val = (
                len(choices) if config.dual_mode else choices.index(config.lookahead_frames)
            )
            self.mode_film = (
                nn.Embedding(positions, 2 * len(config.block_types) * config.width) if config.mode_film else None
            )
        else:
            self.lookahead_embedding = None
            self.mode_film = None

        self.blocks = [
            DualPathAttention(config) if kind == TRANSFORMER else DualPathMamba(config)
            for kind in config.block_types
        ]
        self.denoise_decoder = _Decoder(config.width, self.edges)

        self._policy_index_val = 0
        if config.voice_policy_knob:
            self.policy_embedding = nn.Embedding(len(cfg_lib.SPEECH_POLICIES), config.width)
        else:
            self.policy_embedding = None

        if config.vocals_gated_branch:
            self.vocals_policy_embedding = mx.zeros((1, config.width), dtype=mx.float32)
            self.vocals_adapters = [_VocalsAdapter(config.width) for _ in self.blocks]
            self.vocals_refiner = [DualPathAttention(config) for _ in range(config.vocals_refine_blocks)]
            if config.vocals_refine_blocks:
                self.vocals_refiner_gates = mx.zeros((config.vocals_refine_blocks, config.width), dtype=mx.float32)
            else:
                self.vocals_refiner_gates = None
            self.vocals_decoder = _Decoder(config.width, self.edges)
            self.accompaniment_decoder = _Decoder(config.width, self.edges)
        else:
            self.vocals_policy_embedding = None
            self.vocals_adapters = None
            self.vocals_refiner = None
            self.vocals_refiner_gates = None
            self.vocals_decoder = None
            self.accompaniment_decoder = None

        if config.stereo_cross_channel:
            self.stereo_adapters = [_StereoAdapter(config.width) for _ in self.blocks]
            self.vocals_refiner_stereo = [_StereoAdapter(config.width) for _ in range(config.vocals_refine_blocks)]
        else:
            self.stereo_adapters = None
            self.vocals_refiner_stereo = None

        self._window = dsp.hann_window(config.n_fft)
        self._packed: PackedBands | None = None

    @property
    def window(self) -> mx.array:
        return self._window

    @property
    def offline(self) -> bool:
        if self.config.dual_mode:
            return self._lookahead_index_val == len(self.config.lookahead_frames_choices)
        return not self.config.causal

    @property
    def lookahead_frames(self) -> int:
        if not self.config.lookahead_frames_choices:
            return self.config.lookahead_frames
        if self.offline:
            return 0
        return self.config.lookahead_frames_choices[self._lookahead_index_val]

    def set_lookahead(self, frames: int) -> int:
        choices = self.config.lookahead_frames_choices
        if not choices:
            if frames != self.config.lookahead_frames or not self.config.causal:
                raise ValueError("This checkpoint has no streaming positions to choose from.")
            return frames
        if frames not in choices:
            raise ValueError(f"Look-ahead {frames} is not among trained positions {choices}.")
        self._lookahead_index_val = choices.index(frames)
        return frames

    def set_offline(self) -> None:
        if not self.config.dual_mode:
            raise ValueError("Only a dual-mode checkpoint switches between offline and streaming.")
        self._lookahead_index_val = len(self.config.lookahead_frames_choices)

    @property
    def voice_policies(self) -> tuple[str, ...]:
        return self.config.voice_policies

    @property
    def voice_policy(self) -> str | None:
        if not self.config.voice_policy_knob:
            return None
        return self.voice_policies[self._policy_index_val]

    def set_policy(self, policy: str) -> str:
        if policy not in self.voice_policies:
            raise ValueError(f"Voice policy {policy!r} not in {self.voice_policies}.")
        self._policy_index_val = self.voice_policies.index(policy)
        return policy

    @property
    def vocals(self) -> bool:
        return self.voice_policy == VOCALS

    @property
    def takes_stereo(self) -> bool:
        return self.vocals and self.config.stereo_cross_channel

    def policy_row(self) -> mx.array:
        if self.vocals:
            return self.vocals_policy_embedding[0]
        return self.policy_embedding(mx.array(self._policy_index_val))

    def default_window(self) -> tuple[float, float]:
        chunk = self.config.chunk_seconds
        if self.vocals and self.config.vocals_chunk_seconds:
            chunk = self.config.vocals_chunk_seconds
        return (chunk, self.config.overlap_seconds)

    def packed_bands(self) -> PackedBands:
        if self._packed is None:
            self._packed = PackedBands(self)
        return self._packed

    def invalidate_packed(self) -> None:
        self._packed = None

    def stft(self, audio: mx.array) -> mx.array:
        return dsp.stft(audio, self.config.n_fft, self.config.hop_length, self.window)

    def istft(self, spectrum: mx.array, length: int) -> mx.array:
        return dsp.istft(spectrum, length, self.config.n_fft, self.config.hop_length, self.window)

    def film(self) -> mx.array | None:
        if not self.config.mode_film or self.mode_film is None:
            return None
        return self.mode_film(mx.array(self._lookahead_index_val)).reshape(
            len(self.blocks), 2, self.config.width
        )

    def cast_compute_weights(self, dtype: mx.Dtype) -> None:
        """Casts linear/norm/adapter weights to dtype while leaving scan A_log/D/conv bias intact if needed."""
        def _cast_module(mod):
            if isinstance(mod, (nn.Linear, nn.LayerNorm)):
                mod.set_dtype(dtype)
        for blk in self.blocks:
            blk.apply_to_modules(lambda k, m: m.set_dtype(dtype) if isinstance(m, (nn.Linear, nn.LayerNorm)) else None)
            if isinstance(blk, DualPathAttention):
                blk.band_transformer.self_attn.in_proj_weight = blk.band_transformer.self_attn.in_proj_weight.astype(dtype)
                blk.band_transformer.self_attn.in_proj_bias = blk.band_transformer.self_attn.in_proj_bias.astype(dtype)
        if self.vocals_adapters:
            for a in self.vocals_adapters:
                a.apply_to_modules(lambda k, m: m.set_dtype(dtype) if isinstance(m, (nn.Linear, nn.LayerNorm)) else None)
        if self.vocals_refiner:
            for blk in self.vocals_refiner:
                blk.apply_to_modules(lambda k, m: m.set_dtype(dtype) if isinstance(m, (nn.Linear, nn.LayerNorm)) else None)
                blk.band_transformer.self_attn.in_proj_weight = blk.band_transformer.self_attn.in_proj_weight.astype(dtype)
                blk.band_transformer.self_attn.in_proj_bias = blk.band_transformer.self_attn.in_proj_bias.astype(dtype)
        if self.stereo_adapters:
            for a in self.stereo_adapters:
                a.apply_to_modules(lambda k, m: m.set_dtype(dtype) if isinstance(m, (nn.Linear, nn.LayerNorm)) else None)
        if self.vocals_refiner_stereo:
            for a in self.vocals_refiner_stereo:
                a.apply_to_modules(lambda k, m: m.set_dtype(dtype) if isinstance(m, (nn.Linear, nn.LayerNorm)) else None)

    def encode(self, spectrum: mx.array, dtype: mx.Dtype = mx.float32) -> mx.array:
        return self.packed_bands().encode(self, spectrum, dtype=dtype)

    def features(self, spectrum: mx.array, stereo: bool = False, dtype: mx.Dtype = mx.float32) -> mx.array:
        causal = not self.offline
        vocals = self.vocals
        feats = self.encode(spectrum, dtype=dtype)
        film = self.film()
        for index, block in enumerate(self.blocks):
            feats = block(feats, causal)
            if film is not None:
                f_idx = film[index].astype(feats.dtype)
                feats = feats * (1.0 + f_idx[0]) + f_idx[1]
            if vocals:
                feats = self.vocals_adapters[index](feats)
            if stereo:
                feats = self.stereo_adapters[index](feats)
        if vocals and self.vocals_refiner:
            for index, block in enumerate(self.vocals_refiner):
                gate = self.vocals_refiner_gates[index].astype(feats.dtype)
                feats = feats + gate * (block(feats, causal) - feats)
                if stereo:
                    feats = self.vocals_refiner_stereo[index](feats)
        return feats

    def correction(self, raw: mx.array, spectrum: mx.array) -> mx.array:
        raw32 = raw.astype(mx.float32)
        m = 2.0 * mx.tanh(raw32[..., :2])
        mask_delta = m[..., 0] + 1j * m[..., 1]
        res = bounded_correction(raw32[..., 2:], mx.abs(spectrum), self.config.correction_bound)
        residual = res[..., 0] + 1j * res[..., 1]
        return spectrum * mask_delta + residual

    def stems(
        self,
        audio: mx.array,
        rest: bool = True,
        compute_dtype: mx.Dtype = mx.float32,
    ) -> tuple[mx.array, mx.array | None]:
        stereo = audio.ndim == 3 and audio.shape[1] == 2 and self.takes_stereo
        shaped = stereo or audio.ndim == 2
        if not shaped or audio.shape[-1] == 0:
            raise ValueError("Expected [batch, samples] or [batch, 2, samples] when stereo is enabled.")
        audio32 = audio.astype(mx.float32)
        mono = audio32.reshape(-1, audio32.shape[-1]) if stereo else audio32
        spectrum = self.stft(mono)
        vocals = self.vocals
        packed = self.packed_bands()
        feats = self.features(spectrum, stereo=stereo, dtype=compute_dtype)
        dec = packed.vocals_dec if vocals else packed.denoise_dec
        raw = dec(feats)
        if not self.offline and self.lookahead_frames:
            raw = read_ahead(raw, self.lookahead_frames)
        voice = mono + self.istft(self.correction(raw, spectrum), mono.shape[-1])
        other = None
        if rest:
            other = mono - voice
            if vocals:
                acc_raw = packed.accompaniment_dec(feats)
                other = other + self.istft(self.correction(acc_raw, spectrum), mono.shape[-1])
            other = other.reshape(audio32.shape)
        return voice.reshape(audio32.shape), other

    def __call__(self, audio: mx.array, compute_dtype: mx.Dtype = mx.float32) -> mx.array:
        return self.stems(audio, rest=False, compute_dtype=compute_dtype)[0]

    def _render(
        self,
        audio: mx.array,
        chunk_seconds: float | None,
        overlap_seconds: float | None,
        rest: bool,
        compute_dtype: mx.Dtype,
    ) -> tuple[mx.array, mx.array | None]:
        default_chunk, default_overlap = self.default_window()
        chunk, overlap = cfg_lib.window_samples(
            default_chunk if chunk_seconds is None else chunk_seconds,
            default_overlap if overlap_seconds is None else overlap_seconds,
            self.config.sample_rate,
            self.config.hop_length,
        )
        squeeze = audio.ndim == 1
        if squeeze:
            audio = audio[None, :]
        audio = audio.astype(mx.float32)
        n = audio.shape[-1]
        if n <= chunk:
            voice, other = self.stems(audio, rest=rest, compute_dtype=compute_dtype)
            mx.eval(voice) if other is None else mx.eval(voice, other)
        else:
            out_voice = np.zeros(audio.shape, dtype=np.float32)
            out_other = np.zeros(audio.shape, dtype=np.float32) if rest else None
            weight_np = np.zeros((n,), dtype=np.float32)
            starts = list(range(0, n - chunk, chunk - overlap)) + [n - chunk]
            for index, start in enumerate(starts):
                end = start + chunk
                w = np.ones((chunk,), dtype=np.float32)
                if index > 0:
                    fade_in = starts[index - 1] + chunk - overlap - start
                    w[:fade_in] = 0.0
                    if overlap > 0:
                        w[fade_in : fade_in + overlap] = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
                if overlap > 0 and end < n:
                    w[-overlap:] = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
                v_c, o_c = self.stems(audio[..., start:end], rest=rest, compute_dtype=compute_dtype)
                if o_c is None:
                    mx.eval(v_c)
                else:
                    mx.eval(v_c, o_c)
                out_voice[..., start:end] += np.asarray(v_c, dtype=np.float32) * w
                if rest and o_c is not None:
                    out_other[..., start:end] += np.asarray(o_c, dtype=np.float32) * w
                weight_np[start:end] += w
            denom = np.maximum(weight_np, 1e-6)
            voice = mx.array(out_voice / denom, dtype=mx.float32)
            other = mx.array(out_other / denom, dtype=mx.float32) if rest else None
        if squeeze:
            return voice[0], None if other is None else other[0]
        return voice, other

    def enhance(
        self,
        audio: mx.array,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
        compute_dtype: mx.Dtype = mx.float32,
    ) -> mx.array:
        return self._render(audio, chunk_seconds, overlap_seconds, False, compute_dtype)[0]

    def separate(
        self,
        audio: mx.array,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
        compute_dtype: mx.Dtype = mx.float32,
    ) -> tuple[mx.array, mx.array]:
        v, o = self._render(audio, chunk_seconds, overlap_seconds, True, compute_dtype)
        return v, o  # type: ignore[return-value]
