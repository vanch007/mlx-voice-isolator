import pathlib
import subprocess
import sys
import numpy as np

from mlx_voice_isolator import audio as audio_lib
from mlx_voice_isolator import VoiceIsolator

ROOT = pathlib.Path(__file__).resolve().parent.parent
OFFLINE_CKPT = ROOT / "models" / "denoiser.safetensors"
RT_CKPT = ROOT / "models" / "denoiser_realtime.safetensors"


def test_residual_and_resampling():
    rng = np.random.default_rng(7)
    # 16 kHz input -> resampled to 48k -> back to 16k
    x16 = (0.2 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000.0) + 0.05 * rng.standard_normal(16000)).astype(np.float32)
    vi = VoiceIsolator.load(str(OFFLINE_CKPT), mode="offline", precision="fp32")
    inp, voice, residual = vi.isolate_with_residual(x16, 16000)
    assert inp.shape == x16.shape
    assert voice.shape == x16.shape
    assert residual.shape == x16.shape
    assert np.max(np.abs((voice + residual) - inp)) < 1e-5


def test_stream_chunk_size_invariance():
    wav, sr = audio_lib.load_audio(str(ROOT / "tests" / "fixtures" / "realtime_stream_3s" / "input.wav"))
    vi = VoiceIsolator.load(str(RT_CKPT), mode="streaming", precision="fp32", lookahead_frames=2)

    def run_chunks(step):
        st = vi.stream(block_frames=4, window_frames=600, crossfade_frames=200)
        parts = [st.push(wav[i : i + step]) for i in range(0, len(wav), step)]
        parts.append(st.flush())
        return np.concatenate(parts)

    out_a = run_chunks(1920)
    out_b = run_chunks(12000)
    assert out_a.shape == out_b.shape
    assert float(np.max(np.abs(out_a - out_b))) < 1e-5


def test_cli_smoke(tmp_path: pathlib.Path):
    inp = ROOT / "tests" / "fixtures" / "offline_3s" / "input.wav"
    out = tmp_path / "voice.wav"
    res = tmp_path / "noise.wav"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_voice_isolator.cli",
            str(inp),
            "-o",
            str(out),
            "--residual",
            str(res),
            "-m",
            str(OFFLINE_CKPT),
            "--mode",
            "offline",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.exists() and res.exists()
    assert "RTF=" in proc.stdout
