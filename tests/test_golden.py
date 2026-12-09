import json
import pathlib
import numpy as np
import pytest

from mlx_voice_isolator import audio as audio_lib
from mlx_voice_isolator import VoiceIsolator

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
CASES = sorted(FIXTURES.glob("*/meta.json"))

MODEL_FILES = {
    "models/denoiser.safetensors": ROOT / "models" / "denoiser.safetensors",
    "models/denoiser_realtime.safetensors": ROOT / "models" / "denoiser_realtime.safetensors",
}


@pytest.mark.parametrize("meta_path", CASES, ids=[p.parent.name for p in CASES])
def test_golden_parity_fp32(meta_path: pathlib.Path):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_path = MODEL_FILES[meta["model"]]
    assert model_path.exists(), f"Missing model checkpoint {model_path}"

    wav, sr = audio_lib.load_audio(str(meta_path.parent / "input.wav"))
    assert sr == 48000
    expected = np.load(meta_path.parent / "expected.npy").astype(np.float32)

    vi = VoiceIsolator.load(
        str(model_path),
        mode=meta["mode"],
        precision="fp32",
        lookahead_frames=int(meta.get("lookahead_frames", 0)),
    )

    if meta["mode"] == "offline":
        actual = vi.isolate(
            wav,
            sr,
            chunk_seconds=meta["chunk_seconds"],
            overlap_seconds=meta["overlap_seconds"],
        )
    else:
        runner = meta["runner"]
        stream = vi.stream(
            block_frames=int(runner["block_frames"]),
            cache_frames=runner.get("cache_frames"),
            window_frames=runner.get("window_frames", 0),
            crossfade_frames=runner.get("crossfade_frames"),
        )
        sizes = [int(s) for s in runner["push"]]
        pieces, pos, idx = [], 0, 0
        while pos < len(wav):
            step = sizes[idx % len(sizes)]
            pieces.append(stream.push(wav[pos : pos + step]))
            pos += step
            idx += 1
        pieces.append(stream.flush())
        actual = np.concatenate(pieces)

    assert actual.shape == expected.shape
    max_diff = float(np.max(np.abs(actual - expected)))
    rmse = float(np.sqrt(np.mean((actual - expected) ** 2)))
    cos = float(np.dot(actual, expected) / (np.linalg.norm(actual) * np.linalg.norm(expected) + 1e-12))
    print(f"[{meta_path.parent.name} fp32] max_diff={max_diff:.6e} rmse={rmse:.6e} cos={cos:.8f}")
    assert max_diff <= float(meta["tolerance"]), f"max_diff={max_diff} > {meta['tolerance']}"
    assert cos > 0.999999


@pytest.mark.parametrize("case_name", ["offline_3s", "realtime_stream_3s"])
def test_golden_sanity_bf16(case_name: str):
    meta_path = FIXTURES / case_name / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_path = MODEL_FILES[meta["model"]]
    wav, sr = audio_lib.load_audio(str(meta_path.parent / "input.wav"))
    expected = np.load(meta_path.parent / "expected.npy").astype(np.float32)

    vi = VoiceIsolator.load(
        str(model_path),
        mode=meta["mode"],
        precision="bf16",
        lookahead_frames=int(meta.get("lookahead_frames", 0)),
    )
    actual = vi.isolate(wav, sr)
    cos = float(np.dot(actual, expected) / (np.linalg.norm(actual) * np.linalg.norm(expected) + 1e-12))
    snr_db = float(10.0 * np.log10(np.mean(expected ** 2) / (np.mean((actual - expected) ** 2) + 1e-12)))
    print(f"[{case_name} bf16] cos={cos:.6f} snr={snr_db:.2f} dB")
    assert cos > 0.999
    assert snr_db > 30.0
