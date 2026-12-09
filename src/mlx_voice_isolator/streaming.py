# Copyright 2026 Inworld AI / MLX port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""Pure-MLX streaming inference with incremental KV cache, Mamba recurrence, and dual-lane window crossfade."""

import numpy as np
import mlx.core as mx

from mlx_voice_isolator import model as modeling


class _AttentionState:
    """One lane's time attention past for one attention block."""

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.end: int = 0


class _AttentionCache:
    """Shared rotary tables, capacity, and attention masks for streaming blocks."""

    def __init__(self, frames: int, capacity: int, head_dim: int, window: int) -> None:
        self.frames = frames
        self.capacity = capacity
        self.window = window
        self.cos, self.sin = modeling.rope_tables(capacity, head_dim, mx.float32)
        mx.eval(self.cos, self.sin)
        self.masks: dict[tuple[int, int], mx.array] = {}

    def tables(self, start: int, stop: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        return self.cos[start:stop].astype(dtype), self.sin[start:stop].astype(dtype)

    def mask(self, frames: int, past: int) -> mx.array:
        key = (frames, past)
        if key not in self.masks:
            positions = mx.arange(past + frames)
            queries = (past + mx.arange(frames))[:, None]
            m = positions[None, :] <= queries
            if self.window:
                m = m & (positions[None, :] > queries - self.window)
            mx.eval(m)
            self.masks[key] = m
        return self.masks[key]


class _MambaState:
    def __init__(self) -> None:
        self.carried: tuple[mx.array, mx.array] | None = None


def _clone_states(states: list) -> list:
    out = []
    for state in states:
        if isinstance(state, _MambaState):
            fresh = _MambaState()
            if state.carried is not None:
                fresh.carried = (mx.array(state.carried[0]), mx.array(state.carried[1]))
            out.append(fresh)
        else:
            out.append(_AttentionState())
    return out


def _compact(state: _AttentionState, cache: _AttentionCache) -> None:
    keep = min(state.end, cache.frames)
    shift = state.end - keep
    if not shift:
        return
    cos, sin = cache.tables(shift, shift + 1, state.keys.dtype)
    kept_k = modeling.apply_rope(state.keys[:, :, shift : state.end, :], cos, -sin)
    kept_v = state.values[:, :, shift : state.end, :]
    state.keys = kept_k
    state.values = kept_v
    state.end = keep


def _attend_lane(
    state: _AttentionState,
    cache: _AttentionCache,
    query: mx.array,
    key: mx.array,
    value: mx.array,
) -> mx.array:
    frames = key.shape[1]
    if state.end + frames > cache.capacity:
        _compact(state, cache)
    first = state.end
    cos, sin = cache.tables(first, first + frames, query.dtype)
    k_rot = modeling.apply_rope(key.transpose(0, 2, 1, 3), cos, sin)
    v_t = value.transpose(0, 2, 1, 3)
    if state.keys is None or first == 0:
        state.keys = k_rot
        state.values = v_t
    else:
        state.keys = mx.concatenate([state.keys[:, :, :first, :], k_rot], axis=2)
        state.values = mx.concatenate([state.values[:, :, :first, :], v_t], axis=2)
    state.end = first + frames
    past = min(first, cache.frames)
    k_win = state.keys[:, :, first - past : state.end, :]
    v_win = state.values[:, :, first - past : state.end, :]
    q_rot = modeling.apply_rope(query.transpose(0, 2, 1, 3), cos, sin)
    return modeling._sdpa(q_rot, k_win, v_win, mask=cache.mask(frames, past))


def _attend(
    block: modeling.DualPathAttention,
    features: mx.array,
    states: list[_AttentionState],
    cache: _AttentionCache,
) -> mx.array:
    time_block = block.time_transformer
    attn = time_block.attn
    batch, bands, frames, width = features.shape
    rows = features.reshape(batch * bands, frames, width)
    qkv = attn.qkv(time_block.norm1(rows)).reshape(
        batch * bands, frames, 3, attn.num_heads, attn.head_dim
    )
    query, key, value = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    if len(states) == 1:
        output = _attend_lane(states[0], cache, query, key, value)
    else:
        n_lanes = len(states)
        q_parts = mx.split(query, n_lanes, axis=0)
        k_parts = mx.split(key, n_lanes, axis=0)
        v_parts = mx.split(value, n_lanes, axis=0)
        output = mx.concatenate(
            [_attend_lane(s, cache, qp, kp, vp) for s, qp, kp, vp in zip(states, q_parts, k_parts, v_parts)],
            axis=0,
        )
    if attn.exclusive:
        output = modeling.exclusive(output, value.transpose(0, 2, 1, 3))
    rows = rows + attn.proj(output.transpose(0, 2, 1, 3).reshape(batch * bands, frames, width))
    rows = rows + time_block.ffn_3(modeling.nn.gelu(time_block.ffn_0(time_block.norm2(rows))))
    banded = block.band_transformer(
        rows.reshape(batch, bands, frames, width)
        .transpose(0, 2, 1, 3)
        .reshape(batch * frames, bands, width)
    )
    return banded.reshape(batch, frames, bands, width).transpose(0, 2, 1, 3)


def _time_mamba(
    mamba: modeling.BidirectionalMamba,
    inputs: mx.array,
    states: list[_MambaState],
) -> mx.array:
    if len(states) == 1:
        carried = states[0].carried
    elif states[0].carried is None:
        carried = None
    else:
        carried = (
            mx.concatenate([s.carried[0] for s in states], axis=0),
            mx.concatenate([s.carried[1] for s in states], axis=0),
        )
    forward, new_carried = mamba.forward_blocks(inputs, carried)
    if len(states) == 1:
        states[0].carried = new_carried
    else:
        n_lanes = len(states)
        tails = mx.split(new_carried[0], n_lanes, axis=0)
        ssms = mx.split(new_carried[1], n_lanes, axis=0)
        for s, t, sm in zip(states, tails, ssms):
            s.carried = (t, sm)
    if mamba.causal:
        return mamba.norm(mamba.output_proj(forward + inputs))
    return mamba.norm(
        mamba.output_proj(mx.concatenate([forward + inputs, mx.zeros_like(inputs)], axis=-1))
    )


def _scan(
    block: modeling.DualPathMamba,
    features: mx.array,
    states: list[_MambaState],
) -> mx.array:
    batch, bands, frames, width = features.shape
    rows = features.reshape(batch * bands, frames, width)
    time = rows + _time_mamba(block.time_mamba, rows, states)
    freq = time.reshape(batch, bands, frames, width).transpose(0, 2, 1, 3)
    freq = freq.reshape(batch * frames, bands, width)
    freq = freq + block.freq_mamba(freq)
    return freq.reshape(batch, frames, bands, width).transpose(0, 2, 1, 3)


class Stream:
    """Runs a VoiceIsolatorNetwork incrementally in streaming mode."""

    def __init__(
        self,
        model: modeling.VoiceIsolatorNetwork,
        block_frames: int = 4,
        cache_frames: int | None = None,
        compute_dtype: mx.Dtype = mx.float32,
        lengths: list[int] | None = None,
        window_frames: int | None = None,
        crossfade_frames: int | None = None,
    ) -> None:
        if model.offline:
            raise ValueError(
                "Streaming needs the model at a streaming position: call set_lookahead first."
            )
        if block_frames < 1:
            raise ValueError("Process at least one frame per block.")
        config = model.config
        self.model = model
        self.block_frames = block_frames
        self.cache_frames = (
            cache_frames
            or config.attention_window_frames
            or max(1, round(config.chunk_seconds * config.sample_rate / config.hop_length))
        )
        self.lookahead = model.lookahead_frames
        self.n_fft = config.n_fft
        self.hop = config.hop_length
        self.sample_rate = config.sample_rate
        self.compute_dtype = compute_dtype
        self.states = [
            _AttentionState() if isinstance(block, modeling.DualPathAttention) else _MambaState()
            for block in model.blocks
        ]
        if (window_frames is None) != (crossfade_frames is None):
            raise ValueError("window_frames and crossfade_frames go together.")
        if window_frames is not None and not (0 < crossfade_frames < window_frames):
            raise ValueError("crossfade_frames must be positive and shorter than window_frames.")
        self.window_frames = window_frames
        self.crossfade_frames = crossfade_frames
        self.states_b: list | None = None
        self.boundaries: list[int] = []
        lane = None if window_frames is None else window_frames + crossfade_frames
        if lane is not None and lane <= self.cache_frames + block_frames:
            capacity = lane
        else:
            capacity = self.cache_frames + max(self.cache_frames // 2, block_frames)
        self._bands = model.packed_bands()
        self._attention = _AttentionCache(
            self.cache_frames,
            capacity,
            config.width // config.num_heads,
            config.attention_window_frames,
        )
        self._rank: int | None = None
        self._audio = np.zeros((1, 0), dtype=np.float32)
        self._audio_base = 0
        self._frames = 0
        self._emitted = 0
        self._raw: list[mx.array] = []
        self._spectra: list[mx.array] = []
        self._pending_base = 0
        self._ola = np.zeros((1, self.n_fft), dtype=np.float32)
        self._envelope = np.zeros((1, self.n_fft), dtype=np.float32)
        self._ola_base = 0
        self._released = 0
        self._closed = False
        self._limits = None if lengths is None else [int(n) // self.hop + 1 for n in lengths]
        self._window_np = np.asarray(model.window, dtype=np.float32)

    @property
    def latency_samples(self) -> int:
        return self.n_fft + self.hop * self.lookahead

    @property
    def latency_seconds(self) -> float:
        return self.latency_samples / self.sample_rate

    def _analyze(self, first: int, count: int) -> mx.array:
        start = first * self.hop - self.n_fft // 2
        stop = (first + count - 1) * self.hop - self.n_fft // 2 + self.n_fft
        total = self._audio_base + self._audio.shape[1]
        lo = max(start, self._audio_base)
        hi = min(stop, total)
        if hi > lo:
            audio = self._audio[:, lo - self._audio_base : hi - self._audio_base]
        else:
            lo = hi = start
            audio = self._audio[:, :0]
        if lo > start or hi < stop:
            audio = np.pad(audio, [(0, 0), (lo - start, stop - hi)], mode="constant")
        idx = np.arange(count)[:, None] * self.hop + np.arange(self.n_fft)[None, :]
        segments = audio[:, idx]  # [clips, count, n_fft]
        seg_mx = mx.array(segments, dtype=mx.float32) * self.model.window[None, None, :]
        spec = mx.fft.rfft(seg_mx, n=self.n_fft, axis=-1)  # [clips, count, bins]
        return spec.transpose(1, 0, 2)  # [count, clips, bins]

    def _backbone(self, features: mx.array, lanes: list, film: mx.array | None) -> mx.array:
        if len(lanes) > 1:
            features = mx.repeat(features, len(lanes), axis=0)
        for index, block in enumerate(self.model.blocks):
            states = [lane[index] for lane in lanes]
            if isinstance(block, modeling.DualPathAttention):
                features = _attend(block, features, states, self._attention)
            else:
                features = _scan(block, features, states)
            if film is not None:
                f_idx = film[index].astype(features.dtype)
                features = features * (1.0 + f_idx[0]) + f_idx[1]
        return features

    def _next_cut(self) -> int:
        if self.window_frames is None:
            return self._frames + self.block_frames
        start = self._frames - self._frames % self.window_frames
        crossfade_start = start + self.window_frames - self.crossfade_frames
        if self._frames < crossfade_start:
            return crossfade_start
        return start + self.window_frames

    def _windowed(self, features: mx.array, film: mx.array | None, frames: int) -> mx.array:
        first = self._frames % self.window_frames
        crossfade_start = self.window_frames - self.crossfade_frames
        if first + frames > self.window_frames or (first < crossfade_start < first + frames):
            raise RuntimeError("a block crossed a crossfade start or a window boundary")
        if first >= crossfade_start and self.states_b is None:
            self.states_b = _clone_states(self.states)
        if first < crossfade_start:
            return self._bands.decode(self.model, self._backbone(features, [self.states], film))
        both = self._bands.decode(
            self.model, self._backbone(features, [self.states, self.states_b], film)
        )
        raw, raw_b = mx.split(both, 2, axis=0)
        offsets = mx.arange(first, first + frames, dtype=mx.float32)
        weight = mx.clip((offsets - crossfade_start + 1.0) / float(self.crossfade_frames), 0.0, 1.0)
        weight = weight[None, None, :, None]
        raw = raw * (1.0 - weight) + raw_b * weight
        if first + frames == self.window_frames:
            self.boundaries.append(self._frames + frames)
            self.states, self.states_b = self.states_b, None
        return raw

    def _run_block(self, spectra: mx.array) -> mx.array:
        # spectra: [frames, batch, bins]
        features = self._bands.encode(
            self.model, spectra.transpose(1, 2, 0), dtype=self.compute_dtype
        )
        film = self.model.film()
        if self.window_frames is None:
            raw = self._bands.decode(self.model, self._backbone(features, [self.states], film))
        else:
            raw = self._windowed(features, film, spectra.shape[0])
        mx.eval(raw)
        return raw.transpose(2, 0, 1, 3)  # [frames, batch, bins, 4]

    def _synthesize(self) -> None:
        index = self._emitted
        rows = []
        clips = self._audio.shape[0]
        for clip in range(clips):
            last = (self._frames if self._limits is None else min(self._frames, self._limits[clip])) - 1
            source = min(index + self.lookahead, last) if index <= last else index
            rows.append(self._raw[source - self._pending_base][clip])
        raw = mx.stack(rows, axis=0)
        spectrum = self._spectra[index - self._pending_base]
        delta = self.model.correction(raw, spectrum)
        frame = np.asarray(mx.fft.irfft(delta, n=self.n_fft, axis=-1), dtype=np.float32) * self._window_np
        if self._limits is not None:
            active = np.array([[float(index < lim)] for lim in self._limits], dtype=np.float32)
        else:
            active = np.ones((clips, 1), dtype=np.float32)
        start = index * self.hop - self._ola_base
        needed = start + self.n_fft
        if needed > self._ola.shape[1]:
            grow = needed - self._ola.shape[1]
            self._ola = np.pad(self._ola, [(0, 0), (0, grow)], mode="constant")
            self._envelope = np.pad(self._envelope, [(0, 0), (0, grow)], mode="constant")
        self._ola[:, start:needed] += frame * active
        self._envelope[:, start:needed] += (self._window_np ** 2) * active
        self._emitted += 1

    def _synthesize_ready(self) -> None:
        count = self._frames - self.lookahead - self._emitted
        if count <= 0:
            return
        first = self._emitted - self._pending_base
        raw = mx.stack(
            self._raw[first + self.lookahead : first + self.lookahead + count], axis=0
        )
        spectrum = mx.stack(self._spectra[first : first + count], axis=0)
        delta = self.model.correction(raw, spectrum)
        frames = (
            np.asarray(mx.fft.irfft(delta, n=self.n_fft, axis=-1), dtype=np.float32)
            * self._window_np
        )
        start = self._emitted * self.hop - self._ola_base
        needed = start + (count - 1) * self.hop + self.n_fft
        if needed > self._ola.shape[1]:
            grow = needed - self._ola.shape[1]
            self._ola = np.pad(self._ola, [(0, 0), (0, grow)], mode="constant")
            self._envelope = np.pad(self._envelope, [(0, 0), (0, grow)], mode="constant")
        squared = self._window_np ** 2
        for k in range(count):
            at = start + k * self.hop
            self._ola[:, at : at + self.n_fft] += frames[k]
            self._envelope[:, at : at + self.n_fft] += squared
        self._emitted += count

    def _trim(self) -> None:
        drop = self._emitted - self._pending_base
        self._raw = self._raw[drop:]
        self._spectra = self._spectra[drop:]
        self._pending_base = self._emitted
        keep_from = self._released - self._ola_base
        if keep_from > 0:
            self._ola = self._ola[:, keep_from:]
            self._envelope = self._envelope[:, keep_from:]
            self._ola_base = self._released
        needed_from = min(self._released, max(0, self._frames * self.hop - self.n_fft // 2))
        drop_audio = needed_from - self._audio_base
        if drop_audio > 0:
            self._audio = self._audio[:, drop_audio:]
            self._audio_base = needed_from

    def _advance(self, limit: int) -> None:
        while self._frames < limit:
            count = min(self.block_frames, limit - self._frames, self._next_cut() - self._frames)
            spectra = self._analyze(self._frames, count)
            raw = self._run_block(spectra)
            for f in range(count):
                self._raw.append(raw[f])
                self._spectra.append(spectra[f])
            self._frames += count
        if self._limits is None:
            self._synthesize_ready()
        while self._emitted + self.lookahead < self._frames:
            self._synthesize()
        self._trim()

    def _release(self, upto: int) -> np.ndarray:
        total = self._audio_base + self._audio.shape[1]
        start = self._released
        stop = min(upto, total)
        if stop <= start:
            return np.zeros((self._audio.shape[0], 0), dtype=np.float32)
        offset = self.n_fft // 2 - self._ola_base
        envelope = self._envelope[:, start + offset : stop + offset]
        delta = self._ola[:, start + offset : stop + offset] / np.maximum(envelope, 1e-11)
        self._released = stop
        return self._audio[:, start - self._audio_base : stop - self._audio_base] + delta

    def _accept(self, audio: np.ndarray) -> np.ndarray:
        samples = np.asarray(audio)
        if samples.ndim not in (1, 2) or not np.issubdtype(samples.dtype, np.floating):
            raise ValueError("Push mono float samples [samples] or a batch [clips, samples].")
        rank = samples.ndim
        if self._rank is None:
            self._rank = rank
            clips = samples.shape[0] if rank == 2 else 1
            if self._limits is not None and len(self._limits) != clips:
                raise ValueError("lengths names every clip of the batch.")
            if rank == 2:
                self._audio = np.zeros((clips, 0), dtype=np.float32)
                self._ola = np.zeros((clips, self.n_fft), dtype=np.float32)
                self._envelope = np.zeros((clips, self.n_fft), dtype=np.float32)
        if rank != self._rank or (rank == 2 and samples.shape[0] != self._audio.shape[0]):
            raise ValueError("Every push of a session has the same rank and batch.")
        samples32 = np.ascontiguousarray(samples, dtype=np.float32)
        return samples32 if rank == 2 else samples32[None, :]

    def _deliver(self, released: np.ndarray) -> np.ndarray:
        return released[0] if self._rank != 2 else released

    def push(self, audio: np.ndarray) -> np.ndarray:
        if self._closed:
            raise RuntimeError("The stream was flushed.")
        samples = self._accept(audio)
        self._audio = np.concatenate([self._audio, samples], axis=1)
        total = self._audio_base + self._audio.shape[1]
        computable = (total - self.n_fft // 2) // self.hop + 1
        self._advance(max(0, computable))
        released = self._release(self._emitted * self.hop - self.n_fft // 2)
        self._trim()
        return self._deliver(released)

    def flush(self) -> np.ndarray:
        if self._closed:
            return self._deliver(np.zeros((self._audio.shape[0], 0), dtype=np.float32))
        self._closed = True
        total = self._audio_base + self._audio.shape[1]
        self._advance(total // self.hop + 1)
        while self._emitted < self._frames:
            self._synthesize()
        return self._deliver(self._release(total))
