# Copyright 2026 Inworld AI / MLX port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""Fused Metal kernel and pure-MLX reference for Mamba selective state-space scan."""

from functools import lru_cache
import mlx.core as mx

METAL_STATES = 16

_HEADER = """#include <metal_stdlib>
using namespace metal;
"""

_SOURCE = """
uint index = thread_position_in_grid.x;
uint batch = dims[0];
uint frames = dims[1];
uint channels = dims[2];
if (index >= batch * channels) {
    return;
}
const uint row = index / channels;
const uint channel = index % channels;
float h[STATES];
float rate[STATES];
for (uint n = 0; n < STATES; ++n) {
    rate[n] = a[channel * STATES + n];
    h[n] = CARRYING ? carried[index * STATES + n] : 0.0f;
}
const float skip = d[channel];
for (uint t = 0; t < frames; ++t) {
    const uint at = (row * frames + t) * channels + channel;
    const uint bt = (row * frames + t) * STATES;
    const float step = delta[at];
    const float x = u[at];
    const float drive = step * x;
    float acc = 0.0f;
    for (uint n = 0; n < STATES; ++n) {
        h[n] = precise::exp(step * rate[n]) * h[n] + drive * b[bt + n];
        acc += h[n] * c[bt + n];
    }
    acc += x * skip;
    if (GATED) {
        const float g = z[at];
        acc *= precise::divide(g, 1.0f + precise::exp(-g));
    }
    y[at] = acc;
}
for (uint n = 0; n < STATES; ++n) {
    last[index * STATES + n] = h[n];
}
"""


@lru_cache(maxsize=8)
def _build_kernel(states: int):
    return mx.fast.metal_kernel(
        name=f"selective_scan_s{states}",
        input_names=["u", "delta", "a", "b", "c", "d", "dims", "z", "carried"],
        output_names=["y", "last"],
        header=_HEADER,
        source=_SOURCE,
    )


_DUMMY = mx.zeros((1,), dtype=mx.float32)


def selective_scan(
    u: mx.array,
    delta: mx.array,
    a: mx.array,
    b: mx.array,
    c: mx.array,
    d: mx.array,
    z: mx.array | None = None,
    state: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Runs fused Metal Mamba selective scan in float32.

    Args:
        u: [batch, frames, channels]
        delta: [batch, frames, channels] (positive)
        a: [channels, state] (negative)
        b: [batch, frames, state]
        c: [batch, frames, state]
        d: [channels]
        z: optional gate [batch, frames, channels]
        state: optional initial state [batch, channels, state]
    Returns:
        (y [batch, frames, channels] float32, final_state [batch, channels, state] float32)
    """
    batch, frames, channels = u.shape
    states = a.shape[-1]
    if states > METAL_STATES:
        return selective_scan_reference(u, delta, a, b, c, d, z=z, state=state)
    if batch * channels == 0 or frames == 0:
        h = (
            mx.zeros((batch, channels, states), dtype=mx.float32)
            if state is None
            else state.astype(mx.float32)
        )
        y = mx.zeros((batch, frames, channels), dtype=mx.float32)
        return y, h

    u32 = mx.contiguous(u.astype(mx.float32))
    delta32 = mx.contiguous(delta.astype(mx.float32))
    a32 = mx.contiguous(a.astype(mx.float32))
    b32 = mx.contiguous(b.astype(mx.float32))
    c32 = mx.contiguous(c.astype(mx.float32))
    d32 = mx.contiguous(d.astype(mx.float32))
    dims = mx.array([batch, frames, channels], dtype=mx.uint32)
    z32 = _DUMMY if z is None else mx.contiguous(z.astype(mx.float32))
    st32 = _DUMMY if state is None else mx.contiguous(state.astype(mx.float32))

    kernel = _build_kernel(states)
    total_threads = batch * channels
    tg = min(256, total_threads)
    y, last = kernel(
        inputs=[u32, delta32, a32, b32, c32, d32, dims, z32, st32],
        template=[
            ("STATES", states),
            ("GATED", 1 if z is not None else 0),
            ("CARRYING", 1 if state is not None else 0),
        ],
        grid=(total_threads, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(batch, frames, channels), (batch, channels, states)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return y, last


def selective_scan_reference(
    u: mx.array,
    delta: mx.array,
    a: mx.array,
    b: mx.array,
    c: mx.array,
    d: mx.array,
    z: mx.array | None = None,
    state: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX frame-by-frame reference selective scan in float32."""
    u32 = u.astype(mx.float32)
    delta32 = delta.astype(mx.float32)
    a32 = a.astype(mx.float32)
    b32 = b.astype(mx.float32)
    c32 = c.astype(mx.float32)
    d32 = d.astype(mx.float32)
    batch, frames, channels = u32.shape
    states = a32.shape[-1]
    h = (
        mx.zeros((batch, channels, states), dtype=mx.float32)
        if state is None
        else state.astype(mx.float32)
    )
    ys = []
    for t in range(frames):
        dt_t = delta32[:, t, :, None]
        u_t = u32[:, t, :, None]
        h = mx.exp(dt_t * a32) * h + dt_t * b32[:, t, None, :] * u_t
        y_t = (h * c32[:, t, None, :]).sum(axis=-1) + d32 * u32[:, t]
        ys.append(y_t)
    y = mx.stack(ys, axis=1) if ys else mx.zeros((batch, 0, channels), dtype=mx.float32)
    if z is not None:
        z32 = z.astype(mx.float32)
        y = y * (z32 * mx.sigmoid(z32))
    return y, h
