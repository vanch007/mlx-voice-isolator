import math
import numpy as np
import mlx.core as mx

from mlx_voice_isolator import dsp


def test_periodic_hann_window_symmetry_and_endpoints():
    w = np.asarray(dsp.hann_window(2048))
    assert w.shape == (2048,)
    assert abs(w[0]) < 1e-7
    assert abs(w[1024] - 1.0) < 1e-6
    assert np.allclose(w[1:], w[1:][::-1], atol=1e-6)


def test_stft_istft_roundtrip_reflect_and_short():
    rng = np.random.default_rng(42)
    for n_samples in (480, 2400, 48000, 144000):
        x = rng.standard_normal((2, n_samples)).astype(np.float32) * 0.25
        spec = dsp.stft(mx.array(x))
        rec = dsp.istft(spec, n_samples)
        mx.eval(rec)
        diff = np.max(np.abs(np.asarray(rec) - x))
        assert diff < 1e-5, f"roundtrip diff {diff} too large for len={n_samples}"
