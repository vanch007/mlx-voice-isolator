import numpy as np
import mlx.core as mx
import pytest

from mlx_voice_isolator import scan


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("carrying", [False, True])
@pytest.mark.parametrize("frames", [1, 4, 65])
def test_metal_selective_scan_matches_reference(gated: bool, carrying: bool, frames: int):
    rng = np.random.default_rng(123 + frames + int(gated) * 10 + int(carrying) * 100)
    batch, channels, states = 4, 32, 16
    u = mx.array(rng.standard_normal((batch, frames, channels)).astype(np.float32) * 0.5)
    delta = mx.array(rng.uniform(0.01, 0.5, (batch, frames, channels)).astype(np.float32))
    a = mx.array(-rng.uniform(0.1, 2.0, (channels, states)).astype(np.float32))
    b = mx.array(rng.standard_normal((batch, frames, states)).astype(np.float32) * 0.3)
    c = mx.array(rng.standard_normal((batch, frames, states)).astype(np.float32) * 0.3)
    d = mx.array(rng.standard_normal((channels,)).astype(np.float32))
    z = mx.array(rng.standard_normal((batch, frames, channels)).astype(np.float32)) if gated else None
    st = mx.array(rng.standard_normal((batch, channels, states)).astype(np.float32) * 0.2) if carrying else None

    y_metal, last_metal = scan.selective_scan(u, delta, a, b, c, d, z=z, state=st)
    y_ref, last_ref = scan.selective_scan_reference(u, delta, a, b, c, d, z=z, state=st)
    mx.eval(y_metal, last_metal, y_ref, last_ref)

    y_diff = float(mx.max(mx.abs(y_metal - y_ref)))
    s_diff = float(mx.max(mx.abs(last_metal - last_ref)))
    assert y_diff < 1e-5, f"y_diff={y_diff}"
    assert s_diff < 1e-5, f"s_diff={s_diff}"
