# MLX Voice Isolator

Pure Apple Silicon MLX port of [inworld/voice-isolator](https://huggingface.co/inworld/voice-isolator) (Apache-2.0) — 48 kHz full-band speech isolation & denoising for recorded audio (`voice-isolator-v1`, 64M) and low-latency streaming (`voice-isolator-v1-realtime`, 58M), with **zero PyTorch/torchaudio runtime dependency**.

## Highlights

- **Pure MLX + Custom Metal Kernel**: Mamba selective state-space scan compiled via `mx.fast.metal_kernel`; STFT/iSTFT via `mx.fft`; resampling via `scipy.signal.resample_poly`.
- **Golden Parity Verified**: All 4 official Hugging Face / GitHub golden fixtures (`offline_3s`, `offline_11s`, `realtime_stream_3s`, `realtime_stream_11s`) match the PyTorch reference within `<= 5.36e-7` max absolute error (`cos = 1.000000`).
- **Two Modes**:
  - `offline` (`denoiser.safetensors`, 64M): non-causal full-chunk context + overlapping window crossfade.
  - `streaming` (`denoiser_realtime.safetensors`, 58M): causal attention with incremental RoPE KV cache, carried Mamba recurrence, dual-lane crossfade (`window=600, crossfade=200`), and `20 ms` look-ahead (`62.67 ms` total algorithmic latency).

## Apple M3 Max Benchmarks

Measured via `scripts/benchmark.py` (`outputs/benchmark_m3max.json`, MLX `0.32.5`):

| Mode | Precision | Clip | Inference | Speed | Peak Metal RAM |
|---|---|---|---:|---:|---:|
| Offline (`64M`) | `bf16` | 3.0s | 0.555s | **5.41× realtime** | 2.28 GB |
| Offline (`64M`) | `fp32` | 3.0s | 0.764s | **3.93× realtime** | 2.28 GB |
| Offline (`64M`) | `fp32` | 11.0s | 3.422s | **3.21× realtime** | 3.19 GB |
| Streaming (`58M`, 40ms block) | `fp32` | 11.0s | 25.8 ms/block | **1.29× realtime** | 1.72 GB |

## Quickstart

```bash
cd /Users/vanch/mlx-voice-isolator
source .venv/bin/activate

# 1. Isolate speech + extract background residual
mlx-voice-isolate assets/samples/sample_10.wav \
  -o outputs/voice.wav \
  --residual outputs/noise.wav \
  -m models/denoiser.safetensors \
  --mode offline --precision bf16

# 2. Run parity & unit tests (23 tests)
pytest -v

# 3. Launch local interactive Web A/B/Residual Demo
python scripts/web_demo.py --port 7868
```

## Outputs & Demo Assets

- 15s Before/After/Residual X Video: `outputs/demo_before_after_15s.mp4`
- X Post Copy Draft: `outputs/x_post_draft.md`
- Benchmark Report: `outputs/benchmark_m3max.json`

## Author

- **X (Twitter)**: [@vanchYe](https://x.com/vanchYe) — Mac Local AI / Apple Silicon MLX benchmarks & ports
- **GitHub**: [vanch007](https://github.com/vanch007)
