# MLX Voice Isolator (v1 + v1.5)

Pure Apple Silicon MLX port of [inworld/voice-isolator](https://huggingface.co/inworld/voice-isolator) (Apache-2.0) — 48 kHz full-band speech isolation, denoising, and stereo 2-stem vocal separation for **Voice Isolator v1.5 (131M)**, **v1 offline (64M)**, and **v1 realtime streaming (58M)**, with **zero PyTorch/torchaudio runtime dependency**.

- **Hugging Face v1.5 MLX Weights (Apache-2.0)**: [vanch007/inworld-voice-isolator-v1.5-mlx](https://huggingface.co/vanch007/inworld-voice-isolator-v1.5-mlx)

## Highlights

- **Pure MLX + Custom Metal Kernel**: Mamba selective state-space scan compiled via `mx.fast.metal_kernel`; STFT/iSTFT via `mx.fft`; resampling via `scipy.signal.resample_poly`.
- **Voice Isolator v1.5 Support (`foreground` / `both` / `vocals` stereo 2-stem)**:
  - `foreground` / `both` (64M mono speech core): **`11.59×` realtime** in **`2.43 GB` Metal RAM** (`bf16`) — **1.81× faster and -62.8% RAM** vs official PyTorch MPS.
  - `vocals` (131M stereo 2-stem): **`3.02×` realtime** in **`6.11 GB` Metal RAM** (`bf16`) — **1.77× faster and -71.2% RAM** vs official PyTorch MPS (`21.20 GB` `bf16` / `25.61 GB` `fp32`). Fits comfortably on **16 GB+ Macs**.
- **v1 Golden Parity Verified**: All 4 official fixtures (`offline_3s`, `offline_11s`, `realtime_stream_3s`, `realtime_stream_11s`) match PyTorch within `<= 5.36e-7` max absolute error (`cos = 1.000000`).

## Apple M3 Max Benchmarks

### Voice Isolator v1.5 (38s Complex Action Movie Scene — *Tears of Steel*)

| Policy | Backend & Precision | Inference (38s) | Speed | Peak Memory | vs PyTorch MPS |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `foreground` (64M mono) | **Pure MLX `bf16`** | **3.28s** | **11.59× RT** | **2.43 GB Metal** | **1.81× faster, -62.8% RAM** |
| `foreground` (64M mono) | PyTorch MPS `bf16` | 5.95s | 6.39× RT | 6.54 GB | baseline |
| `vocals` (131M stereo) | **Pure MLX `bf16`** | **12.58s** | **3.02× RT** | **6.11 GB Metal** | **1.77× faster, -71.2% RAM** |
| `vocals` (131M stereo) | PyTorch MPS `bf16` | 22.27s | 1.71× RT | 21.20 GB | baseline |
| `vocals` (131M stereo) | PyTorch MPS `fp32` | 32.03s | 1.19× RT | 25.61 GB | OOMs 16/24 GB Macs |

> **Important Apple Silicon Notes**:
> 1. Always use `--precision bf16` or `fp32` (never `fp16` — `fp16` overflows to `NaN` on Apple Silicon).
> 2. On intense movie/action scenes with shouting over explosions, `foreground` can treat screams as noise (`-13` to `-14.7 dB` drop), while `--policy vocals` preserves full shouted dialogue while suppressing pure music/SFX gaps down to `-78` to `-83 dB`.

### Voice Isolator v1 (`scripts/benchmark.py`, MLX `0.32.5`)

| Mode | Precision | Clip | Inference | Speed | Peak Metal RAM |
|---|---|---|---:|---:|---:|
| Offline (`64M`) | `bf16` | 3.0s | 0.555s | **5.41× realtime** | 2.28 GB |
| Offline (`64M`) | `fp32` | 3.0s | 0.764s | **3.93× realtime** | 2.28 GB |
| Offline (`64M`) | `fp32` | 11.0s | 3.422s | **3.21× realtime** | 3.19 GB |
| Streaming (`58M`, 40ms block) | `fp32` | 11.0s | 25.8 ms/block | **1.29× realtime** | 1.72 GB |

## Quickstart

```bash
git clone https://github.com/vanch007/mlx-voice-isolator.git
cd mlx-voice-isolator
pip install -e .

# 1. Voice Isolator v1.5 — Fast speech isolation (auto-downloads from HF, 2.43 GB Metal)
mlx-voice-isolate input.wav \
  -o outputs/voice.wav \
  --residual outputs/bg.wav \
  -m voice-isolator-v1.5 --policy foreground --precision bf16

# 2. Voice Isolator v1.5 — Stereo 2-stem vocals + FX/music separation (6.11 GB Metal)
mlx-voice-isolate movie_clip.wav \
  -o outputs/vocals_stereo.wav \
  --residual outputs/fx_score.wav \
  -m voice-isolator-v1.5 --policy vocals --precision bf16

# 3. Run parity & unit tests
pytest -v
```

## Author

- X: [@vanchYe](https://x.com/vanchYe)
