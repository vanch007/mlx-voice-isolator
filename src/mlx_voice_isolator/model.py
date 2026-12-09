# Copyright 2026 Inworld AI / MLX port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""Pure-MLX VoiceIsolatorNetwork: band-split dual-path Transformer + Mamba."""

import math
import mlx.core as mx
import mlx.nn as nn

from mlx_voice_isolator import config as cfg_lib
from mlx_voice_isolator import dsp
from mlx_voice_isolator import scan

TRANSFORMER = cfg_lib.TRANSFORMER
MAMBA = cfg_lib.MAMBA


def rope_tables(frames: int, head_dim: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """Cosine and sine tables [frames, head_dim / 2] of rotary positions."""
    half = head_dim // 2
    inv = mx.power(10000.0, -mx.arange(0, half, dtype=mx.float32) / float(half))
    pos = mx.arange(frames, dtype=mx.float32)
    angles = pos[:, None] * inv[None, :]
    return mx.cos(angles).astype(dtype), mx.sin(angles).astype(dtype)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotates ``x`` [batch, heads, frames, head_dim] using half-split rotary tables."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return mx.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def exclusive(output: mx.array, value: mx.array) -> mx.array:
    """Removes each token's component along its own value, in float32."""
    o32 = output.astype(mx.float32)
    v32 = value.astype(mx.float32)
    num = (o32 * v32).sum(axis=-1, keepdims=True)
    den = mx.maximum((v32 * v32).sum(axis=-1, keepdims=True), 1e-6)
    return (o32 - (num / den) * v32).astype(output.dtype)


def bounded_correction(raw: mx.array, reference_abs: mx.array, bound: float) -> mx.array:
    """Bounds each complex correction's magnitude relative to its bin."""
    components = mx.tanh(raw.astype(mx.float32))
    norm = mx.maximum(
        mx.sqrt((components * components).sum(axis=-1, keepdims=True)),
        1.0,
    )
    return (components / norm) * (bound * reference_abs[..., None])


def window_mask(frames: int, window: int) -> mx.array:
    """[frames, frames] boolean causal mask bounded to ``window`` frames."""
    positions = mx.arange(frames)
    lag = positions[:, None] - positions[None, :]
    return (lag >= 0) & (lag < window)


def _sdpa(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    mask=None,
) -> mx.array:
    scale = 1.0 / math.sqrt(query.shape[-1])
    return mx.fast.scaled_dot_product_attention(query, key, value, scale=scale, mask=mask)


class _TimeAttention(nn.Module):
    """Self attention along time with rotary positions."""

    def __init__(
        self,
        width: int,
        num_heads: int,
        exclusive_attention: bool,
        window: int = 0,
    ) -> None:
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
    """A pre-norm transformer layer along time."""

    def __init__(self, config: cfg_lib.VoiceIsolatorConfig, exclusive_attention: bool) -> None:
        super().__init__()
        width = config.width
        self.norm1 = nn.LayerNorm(width)
        self.attn = _TimeAttention(
            width, config.num_heads, exclusive_attention, config.attention_window_frames
        )
        self.norm2 = nn.LayerNorm(width)
        self.ffn_0 = nn.Linear(width, 4 * width)
        self.ffn_3 = nn.Linear(4 * width, width)

    def __call__(self, x: mx.array, causal: bool) -> mx.array:
        x = x + self.attn(self.norm1(x), causal)
        return x + self.ffn_3(nn.gelu(self.ffn_0(self.norm2(x))))


class _MultiheadSelfAttention(nn.Module):
    """Matches PyTorch MultiheadAttention weight keys (in_proj_weight/bias, out_proj)."""

    def __init__(self, width: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.in_proj_weight = mx.zeros((3 * width, width), dtype=mx.float32)
        self.in_proj_bias = mx.zeros((3 * width,), dtype=mx.float32)
        self.out_proj = nn.Linear(width, width)


class _BandTransformer(nn.Module):
    """A pre-norm transformer layer across the bands of one frame."""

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
        qkv = normed @ self.self_attn.in_proj_weight.T + self.self_attn.in_proj_bias
        qkv = qkv.reshape(batch, bands, 3, heads, head_dim).transpose(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        output = _sdpa(query, key, value, mask=None)
        if self.exclusive:
            output = exclusive(output, value)
        proj = self.self_attn.out_proj(output.transpose(0, 2, 1, 3).reshape(batch, bands, width))
        x = x + proj
        return x + self.linear2(nn.gelu(self.linear1(self.norm2(x))))


class DualPathAttention(nn.Module):
    """Attention along time within each band, then across bands."""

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
    """Holds PyTorch Conv1d(inner, inner, k, groups=inner) weights [inner, 1, k]."""

    def __init__(self, inner: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.weight = mx.zeros((inner, 1, kernel_size), dtype=mx.float32)
        self.bias = mx.zeros((inner,), dtype=mx.float32)


class Mamba(nn.Module):
    """One selective state-space layer, with carried state for streaming."""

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
        self.A_log = mx.log(
            mx.repeat(mx.arange(1, state + 1, dtype=mx.float32)[None, :], inner, axis=0)
        )
        self.D = mx.ones((inner,), dtype=mx.float32)
        self.out_proj = nn.Linear(inner, width, bias=False)

    def __call__(
        self,
        x: mx.array,
        state: tuple[mx.array, mx.array] | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        batch, frames, _ = x.shape
        xz = self.in_proj(x)
        u, z = mx.split(xz, 2, axis=-1)
        needed = self.conv_kernel - 1
        if state is None:
            prev = mx.zeros((batch, needed, u.shape[-1]), dtype=u.dtype)
        else:
            # state[0] is [batch, inner, needed] matching PyTorch convention
            prev = state[0].transpose(0, 2, 1).astype(u.dtype)
        src = mx.concatenate([prev, u], axis=1)
        tail = src[:, src.shape[1] - needed :, :].transpose(0, 2, 1)

        # Depthwise causal conv over k=4 (generalized over kernel_size)
        w = self.conv1d.weight[:, 0, :].astype(u.dtype)  # [inner, k]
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
            u_conv,
            delta,
            a,
            b,
            c,
            self.D,
            z=z,
            state=None if state is None else state[1],
        )
        return self.out_proj(y.astype(xz.dtype)), (tail, ssm)


class BidirectionalMamba(nn.Module):
    """Forward and backward scans projected together; forward only if causal."""

    def __init__(
        self, width: int, state: int, convolution: int, expand: int, causal: bool
    ) -> None:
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
            return self.norm(
                self.output_proj(mx.concatenate([forward + x, mx.zeros_like(x)], axis=-1))
            )
        backward, _ = self.backward_blocks(x[:, ::-1, :])
        return self.norm(
            self.output_proj(
                mx.concatenate([forward + x, backward[:, ::-1, :] + x], axis=-1)
            )
        )


class DualPathMamba(nn.Module):
    """Mamba along time within each band, then across bands."""

    def __init__(self, config: cfg_lib.VoiceIsolatorConfig) -> None:
        super().__init__()
        args = (
            config.width,
            config.mamba_state,
            config.mamba_conv,
            config.mamba_expand,
        )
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


class _BandEncoder(nn.Module):
    """Matches PyTorch Sequential(LayerNorm(2*w), Linear(2*w, width))."""

    def __init__(self, in_dim: int, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.linear = nn.Linear(in_dim, width)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear(self.norm(x))


class _BandHead(nn.Module):
    """Matches PyTorch Sequential(LayerNorm(w), Linear(w, w), GELU(), Linear(w, 4*bw))."""

    def __init__(self, width: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, out_dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(self.norm(x))))


class _Decoder(nn.Module):
    """Per-band heads: a complex mask and a residual for every bin."""

    def __init__(self, width: int, edges: list[tuple[int, int]]) -> None:
        super().__init__()
        self.edges = edges
        self.condition = nn.Linear(2, 2 * width)
        self.heads = [_BandHead(width, 4 * (end - start)) for start, end in edges]


class PackedBands:
    """Packs all 46 per-band encoders and decoder heads into padded batched matmuls."""

    def __init__(self, model: "VoiceIsolatorNetwork") -> None:
        edges = model.edges
        widths = [end - start for start, end in edges]
        inputs, outputs = 2 * max(widths), 4 * max(widths)
        bins = edges[-1][1]
        self.bands = len(edges)

        import numpy as np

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

        head_nw = []
        head_nb = []
        head_w = []
        head_b = []
        out_w = np.zeros((self.bands, model.config.width, outputs), dtype=np.float32)
        out_b = np.zeros((self.bands, 1, outputs), dtype=np.float32)

        for band, (enc, head) in enumerate(zip(model.encoders, model.denoise_decoder.heads)):
            in_d = enc.norm.weight.shape[0]
            enc_nw[band, :in_d] = np.asarray(enc.norm.weight.astype(mx.float32))
            enc_nb[band, :in_d] = np.asarray(enc.norm.bias.astype(mx.float32))
            enc_w[band, :in_d, :] = np.asarray(enc.linear.weight.astype(mx.float32)).T
            enc_b[band, 0, :] = np.asarray(enc.linear.bias.astype(mx.float32))

            head_nw.append(head.norm.weight.astype(mx.float32))
            head_nb.append(head.norm.bias.astype(mx.float32))
            head_w.append(head.fc1.weight.astype(mx.float32).T)
            head_b.append(head.fc1.bias.astype(mx.float32))

            out_d = head.fc2.weight.shape[0]
            out_w[band, :, :out_d] = np.asarray(head.fc2.weight.astype(mx.float32)).T
            out_b[band, 0, :out_d] = np.asarray(head.fc2.bias.astype(mx.float32))

        self.encoder_eps = 1e-5
        self.encoder_norm_weight = mx.array(enc_nw)
        self.encoder_norm_bias = mx.array(enc_nb)
        self.encoder_weight = mx.array(enc_w)
        self.encoder_bias = mx.array(enc_b)

        self.head_eps = 1e-5
        self.head_norm_weight = mx.stack(head_nw, axis=0)[:, None, :]
        self.head_norm_bias = mx.stack(head_nb, axis=0)[:, None, :]
        self.head_weight = mx.stack(head_w, axis=0)
        self.head_bias = mx.stack(head_b, axis=0)[:, None, :]
        self.out_weight = mx.array(out_w)
        self.out_bias = mx.array(out_b)
        self._controls = mx.array([1.0, 0.0], dtype=mx.float32)

    def encode(
        self,
        model: "VoiceIsolatorNetwork",
        spectrum: mx.array,
        dtype: mx.Dtype,
    ) -> mx.array:
        """spectrum [batch, bins, frames] complex64 -> [batch, bands, frames, width] in dtype."""
        batch, bins, frames = spectrum.shape
        re_im = mx.stack([spectrum.real, spectrum.imag], axis=-1)  # [B, bins, T, 2]
        comp = re_im.transpose(0, 2, 1, 3).reshape(batch * frames, 2 * bins)
        comp = mx.pad(comp, [(0, 0), (0, 1)], constant_values=0.0)
        x = comp[:, self.gather].transpose(1, 0, 2)  # [bands, B*T, inputs]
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
        return features

    def decode(self, model: "VoiceIsolatorNetwork", features: mx.array) -> mx.array:
        """features [batch, bands, frames, width] -> [batch, bins, frames, 4] float32."""
        batch, bands, frames, width = features.shape
        dtype = features.dtype
        cond = model.denoise_decoder.condition(self._controls.astype(dtype))
        scale, shift = mx.split(cond, 2, axis=-1)
        x = (features * (1.0 + scale) + shift).transpose(1, 0, 2, 3).reshape(bands, batch * frames, width)
        x = mx.fast.layer_norm(x, None, None, self.head_eps)
        x = x * self.head_norm_weight.astype(dtype) + self.head_norm_bias.astype(dtype)
        x = nn.gelu(mx.matmul(x, self.head_weight.astype(dtype)) + self.head_bias.astype(dtype))
        x = mx.matmul(x, self.out_weight.astype(dtype)) + self.out_bias.astype(dtype)
        x = x.transpose(1, 0, 2).reshape(batch * frames, -1)[:, self.keep]
        return x.astype(mx.float32).reshape(batch, frames, -1, 4).transpose(0, 2, 1, 3)


def read_ahead(raw: mx.array, frames: int) -> mx.array:
    """The decoder's output for frame t taken from frame t + ``frames``."""
    total = raw.shape[2]
    index = mx.minimum(mx.arange(total) + frames, total - 1)
    return raw[:, :, index, :]


class VoiceIsolatorNetwork(nn.Module):
    """Pure-MLX VoiceIsolatorNetwork over 48 kHz mono audio."""

    def __init__(self, config: cfg_lib.VoiceIsolatorConfig) -> None:
        super().__init__()
        self.config = config
        self.edges = cfg_lib.band_edges(config)
        self.encoders = [
            _BandEncoder(2 * (end - start), config.width) for start, end in self.edges
        ]
        self.band_embedding = mx.zeros((len(self.edges), config.width), dtype=mx.float32)

        choices = config.lookahead_frames_choices
        self._lookahead_index_val = 0
        if choices:
            positions = len(choices) + (1 if config.dual_mode else 0)
            self.lookahead_embedding = nn.Embedding(positions, config.width)
            self._lookahead_index_val = (
                len(choices) if config.dual_mode else choices.index(config.lookahead_frames)
            )
            if config.mode_film:
                self.mode_film = nn.Embedding(positions, 2 * len(config.block_types) * config.width)
            else:
                self.mode_film = None
        else:
            self.lookahead_embedding = None
            self.mode_film = None

        self.blocks = [
            DualPathAttention(config) if kind == TRANSFORMER else DualPathMamba(config)
            for kind in config.block_types
        ]
        self.denoise_decoder = _Decoder(config.width, self.edges)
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

    def default_window(self) -> tuple[float, float]:
        return (self.config.chunk_seconds, self.config.overlap_seconds)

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

    def encode(self, spectrum: mx.array, dtype: mx.Dtype = mx.float32) -> mx.array:
        return self.packed_bands().encode(self, spectrum, dtype=dtype)

    def features(self, spectrum: mx.array, dtype: mx.Dtype = mx.float32) -> mx.array:
        causal = not self.offline
        feats = self.encode(spectrum, dtype=dtype)
        film = self.film()
        for index, block in enumerate(self.blocks):
            feats = block(feats, causal)
            if film is not None:
                f_idx = film[index].astype(feats.dtype)
                feats = feats * (1.0 + f_idx[0]) + f_idx[1]
        return feats

    def correction(self, raw: mx.array, spectrum: mx.array) -> mx.array:
        raw32 = raw.astype(mx.float32)
        m = 2.0 * mx.tanh(raw32[..., :2])
        mask_delta = m[..., 0] + 1j * m[..., 1]
        res = bounded_correction(raw32[..., 2:], mx.abs(spectrum), self.config.correction_bound)
        residual = res[..., 0] + 1j * res[..., 1]
        return spectrum * mask_delta + residual

    def __call__(self, audio: mx.array, compute_dtype: mx.Dtype = mx.float32) -> mx.array:
        """Isolates mono audio [batch, samples] float32."""
        if audio.ndim != 2 or audio.shape[-1] == 0:
            raise ValueError("Expected nonempty mono audio [batch, samples].")
        audio32 = audio.astype(mx.float32)
        spectrum = self.stft(audio32)
        feats = self.features(spectrum, dtype=compute_dtype)
        raw = self.packed_bands().decode(self, feats)
        if not self.offline and self.lookahead_frames:
            raw = read_ahead(raw, self.lookahead_frames)
        return audio32 + self.istft(self.correction(raw, spectrum), audio32.shape[-1])

    def enhance(
        self,
        audio: mx.array,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
        compute_dtype: mx.Dtype = mx.float32,
    ) -> mx.array:
        """Isolates [samples] or [batch, samples] of any length with overlapping crossfade windows."""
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
            out = self(audio, compute_dtype=compute_dtype)
        else:
            import numpy as np

            out_np = np.zeros((audio.shape[0], n), dtype=np.float32)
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
                y_chunk = self(audio[:, start:end], compute_dtype=compute_dtype)
                mx.eval(y_chunk)
                out_np[:, start:end] += np.asarray(y_chunk, dtype=np.float32) * w[None, :]
                weight_np[start:end] += w
            out = mx.array(out_np / np.maximum(weight_np, 1e-6)[None, :], dtype=mx.float32)
        return out[0] if squeeze else out
