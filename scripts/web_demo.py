#!/usr/bin/env python3
"""Interactive local Web A/B/Residual Demo for Pure-MLX Voice Isolator (zero extra deps)."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import pathlib
import subprocess
import tempfile
import threading
import time
import urllib.parse

import mlx.core as mx
import numpy as np
import soundfile as sf

from mlx_voice_isolator import audio as audio_lib
from mlx_voice_isolator import VoiceIsolator

ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "assets" / "samples"
OFFLINE_CKPT = ROOT / "models" / "denoiser.safetensors"
RT_CKPT = ROOT / "models" / "denoiser_realtime.safetensors"

_MODEL_LOCK = threading.Lock()
_MODELS: dict[tuple[str, str], VoiceIsolator] = {}


def get_isolator(mode: str, precision: str) -> VoiceIsolator:
    key = (mode, precision)
    with _MODEL_LOCK:
        if key not in _MODELS:
            ckpt = OFFLINE_CKPT if mode == "offline" else RT_CKPT
            vi = VoiceIsolator.load(
                str(ckpt),
                mode=mode,
                precision=precision,
                lookahead_frames=2 if mode == "streaming" else 0,
            )
            # Warmup Metal kernels with 0.5s silence
            _ = vi.isolate(np.zeros(24000, dtype=np.float32), 48000)
            _MODELS[key] = vi
        return _MODELS[key]


def decode_audio_bytes(data: bytes, filename: str) -> tuple[np.ndarray, int]:
    suffix = pathlib.Path(filename or "audio.wav").suffix.lower() or ".wav"
    try:
        with io.BytesIO(data) as bio:
            x, sr = sf.read(bio, dtype="float32", always_2d=True)
            return np.ascontiguousarray(x.mean(axis=1), dtype=np.float32), int(sr)
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf_in:
            tf_in.write(data)
            in_path = tf_in.name
        out_path = in_path + ".wav"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", in_path, "-ar", "48000", "-ac", "1", "-c:a", "pcm_f32le", out_path],
                check=True,
            )
            return audio_lib.load_audio(out_path)
        finally:
            for p in (in_path, out_path):
                if os.path.exists(p):
                    os.remove(p)


def wav_to_b64(wav: np.ndarray, sr: int) -> str:
    peak = float(np.max(np.abs(wav))) if wav.size else 1.0
    if peak > 0.99:
        wav = wav / peak * 0.99
    bio = io.BytesIO()
    sf.write(bio, wav.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(bio.getvalue()).decode("ascii")


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MLX Voice Isolator · Pure Apple Silicon Demo</title>
<style>
  :root {
    --bg: #0b0f19; --card: #121826; --border: #243048; --text: #e2e8f0; --muted: #94a3b8;
    --amber: #f59e0b; --cyan: #38bdf8; --emerald: #10b981; --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif;
    background: radial-gradient(circle at 50% 0%, #152238 0%, var(--bg) 60%); color: var(--text); min-height: 100vh; padding: 28px 20px; }
  .wrap { max-width: 1040px; margin: 0 auto; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 22px; }
  h1 { font-size: 24px; margin: 0; letter-spacing: -0.02em; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .pills { display: flex; gap: 8px; flex-wrap: wrap; }
  .pill { font-family: ui-monospace, Menlo, monospace; font-size: 12px; padding: 5px 10px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.35); color: var(--cyan); }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 16px; }
  .controls { display: grid; grid-template-columns: 1.5fr 1fr 1fr auto; gap: 12px; align-items: end; }
  @media (max-width: 780px) { .controls { grid-template-columns: 1fr; } }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
  select, input[type=file] { width: 100%; background: #0d1320; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; font-size: 13px; }
  button { cursor: pointer; border: none; border-radius: 9px; font-weight: 600; font-size: 13px; transition: 0.15s ease; }
  .btn-primary { background: linear-gradient(135deg, #0ea5e9, #10b981); color: #05101a; padding: 11px 18px; }
  .btn-primary:disabled { opacity: 0.5; cursor: wait; }
  .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
  @media (max-width: 700px) { .metrics { grid-template-columns: repeat(2, 1fr); } }
  .metric { background: #0d1320; border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .metric .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
  .metric .v { font-family: ui-monospace, Menlo, monospace; font-size: 20px; font-weight: 700; margin-top: 4px; color: var(--cyan); }
  .ab-bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; }
  .ab-btn { padding: 10px 16px; background: #0d1320; color: var(--muted); border: 1px solid var(--border); }
  .ab-btn.active-a { background: rgba(245, 158, 11, 0.18); border-color: var(--amber); color: #fcd34d; }
  .ab-btn.active-b { background: rgba(16, 185, 129, 0.2); border-color: var(--emerald); color: #6ee7b7; }
  .ab-btn.active-r { background: rgba(167, 139, 250, 0.2); border-color: var(--violet); color: #ddd6fe; }
  .play-btn { background: #e2e8f0; color: #0b0f19; padding: 10px 18px; }
  canvas { width: 100%; height: 210px; background: #080c14; border: 1px solid var(--border); border-radius: 10px; display: block; }
  .dl-row { display: flex; gap: 12px; margin-top: 12px; flex-wrap: wrap; align-items: center; font-size: 12px; color: var(--muted); }
  .dl-row a { color: var(--cyan); text-decoration: none; font-weight: 600; }
  .status { font-size: 13px; color: var(--muted); margin-left: auto; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Inworld Voice Isolator → Pure Apple Silicon MLX</h1>
      <div class="sub">48 kHz Full-Band Voice Isolation · Custom Metal Selective Scan · Zero PyTorch</div>
    </div>
    <div class="pills">
      <span class="pill">MLX Metal GPU</span>
      <span class="pill">64M Offline / 58M Realtime</span>
      <span class="pill">Synced A / B / Residual</span>
    </div>
  </header>

  <div class="card">
    <div class="controls">
      <div>
        <label>Sample Clip (or Upload Below)</label>
        <select id="sampleSelect"></select>
        <input id="fileInput" type="file" accept="audio/*" style="margin-top:8px">
      </div>
      <div>
        <label>Checkpoint & Mode</label>
        <select id="modeSelect">
          <option value="offline">Offline (v1 · 64M · Best Quality)</option>
          <option value="streaming">Streaming (v1-realtime · 58M · 20ms LA)</option>
        </select>
      </div>
      <div>
        <label>Compute Precision</label>
        <select id="precSelect">
          <option value="fp32">fp32 (Golden Parity 1e-7)</option>
          <option value="bf16">bf16 (Mixed Precision)</option>
        </select>
      </div>
      <button id="runBtn" class="btn-primary">Isolate on MLX</button>
    </div>
  </div>

  <div class="metrics">
    <div class="metric"><div class="k">Speed</div><div class="v" id="mSpeed">—</div></div>
    <div class="metric"><div class="k">Inference / Audio</div><div class="v" id="mTime">—</div></div>
    <div class="metric"><div class="k">Peak Metal RAM</div><div class="v" id="mMem">—</div></div>
    <div class="metric"><div class="k">Noise / Voice Ratio</div><div class="v" id="mDb">—</div></div>
  </div>

  <div class="card">
    <div class="ab-bar">
      <button id="playBtn" class="play-btn" disabled>▶ Play</button>
      <button id="btnA" class="ab-btn" disabled>1 · Before (Noisy)</button>
      <button id="btnB" class="ab-btn" disabled>2 · After (Pure MLX)</button>
      <button id="btnR" class="ab-btn" disabled>3 · Residual (Noise)</button>
      <span class="status" id="statusTxt">Select a sample or upload audio, then click Isolate on MLX.</span>
    </div>
    <canvas id="waveCanvas" width="1000" height="210"></canvas>
    <div class="dl-row">
      <span>Keys: <b>Space</b> Play/Pause · <b>1</b> Before · <b>2</b> After MLX · <b>3</b> Residual</span>
      <a id="dlVoice" style="display:none" download="isolated_voice_mlx.wav">⬇ Download Voice WAV</a>
      <a id="dlNoise" style="display:none" download="extracted_noise_mlx.wav">⬇ Download Residual WAV</a>
    </div>
  </div>
</div>

<script>
const sampleSelect = document.getElementById('sampleSelect');
const fileInput = document.getElementById('fileInput');
const modeSelect = document.getElementById('modeSelect');
const precSelect = document.getElementById('precSelect');
const runBtn = document.getElementById('runBtn');
const playBtn = document.getElementById('playBtn');
const btnA = document.getElementById('btnA');
const btnB = document.getElementById('btnB');
const btnR = document.getElementById('btnR');
const statusTxt = document.getElementById('statusTxt');
const canvas = document.getElementById('waveCanvas');
const ctx = canvas.getContext('2d');

let audioCtx = null;
let buffers = { a: null, b: null, r: null };
let gains = { a: null, b: null, r: null };
let sources = [];
let activeTrack = 'b';
let playing = false;
let startTime = 0;
let offsetSec = 0;
let rafId = null;

async function initSamples() {
  const res = await fetch('/api/samples');
  const data = await res.json();
  sampleSelect.innerHTML = data.samples.map(s => `<option value="${s}">${s}</option>`).join('');
}
initSamples();

function b64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

function stopPlayback(resetOffset = false) {
  sources.forEach(s => { try { s.stop(); } catch {} });
  sources = [];
  if (playing && audioCtx) offsetSec += audioCtx.currentTime - startTime;
  if (resetOffset) offsetSec = 0;
  playing = false;
  playBtn.textContent = '▶ Play';
  if (rafId) cancelAnimationFrame(rafId);
  drawWave();
}

function setTrack(t) {
  activeTrack = t;
  btnA.className = 'ab-btn' + (t === 'a' ? ' active-a' : '');
  btnB.className = 'ab-btn' + (t === 'b' ? ' active-b' : '');
  btnR.className = 'ab-btn' + (t === 'r' ? ' active-r' : '');
  if (audioCtx && gains.a) {
    const now = audioCtx.currentTime;
    gains.a.gain.setTargetAtTime(t === 'a' ? 1 : 0, now, 0.012);
    gains.b.gain.setTargetAtTime(t === 'b' ? 1 : 0, now, 0.012);
    gains.r.gain.setTargetAtTime(t === 'r' ? 1 : 0, now, 0.012);
  }
  drawWave();
}

function togglePlay() {
  if (!buffers.a) return;
  if (playing) { stopPlayback(false); return; }
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === 'suspended') audioCtx.resume();
  const dur = buffers.a.duration;
  if (offsetSec >= dur) offsetSec = 0;

  gains.a = audioCtx.createGain();
  gains.b = audioCtx.createGain();
  gains.r = audioCtx.createGain();
  gains.a.gain.value = activeTrack === 'a' ? 1 : 0;
  gains.b.gain.value = activeTrack === 'b' ? 1 : 0;
  gains.r.gain.value = activeTrack === 'r' ? 1 : 0;
  gains.a.connect(audioCtx.destination);
  gains.b.connect(audioCtx.destination);
  gains.r.connect(audioCtx.destination);

  sources = ['a', 'b', 'r'].map(k => {
    const src = audioCtx.createBufferSource();
    src.buffer = buffers[k];
    src.connect(gains[k]);
    src.start(0, offsetSec);
    return src;
  });
  sources[0].onended = () => {
    if (playing && audioCtx.currentTime - startTime + offsetSec >= dur - 0.05) {
      stopPlayback(true);
    }
  };
  startTime = audioCtx.currentTime;
  playing = true;
  playBtn.textContent = '⏸ Pause';
  loopDraw();
}

function drawEnvelope(buf, yMid, ampH, color, alpha) {
  if (!buf) return;
  const ch = buf.getChannelData(0);
  const w = canvas.width;
  const step = Math.max(1, Math.floor(ch.length / w));
  ctx.fillStyle = color;
  ctx.globalAlpha = alpha;
  for (let x = 0; x < w; x++) {
    let mn = 0, mxv = 0;
    const i0 = x * step;
    const i1 = Math.min(ch.length, i0 + step);
    for (let i = i0; i < i1; i++) {
      if (ch[i] < mn) mn = ch[i];
      if (ch[i] > mxv) mxv = ch[i];
    }
    const y1 = yMid - mxv * ampH;
    const y2 = yMid - mn * ampH;
    ctx.fillRect(x, y1, 1, Math.max(1.5, y2 - y1));
  }
  ctx.globalAlpha = 1.0;
}

function drawWave() {
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#080c14';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#1e293b';
  ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();

  drawEnvelope(buffers.a, h * 0.27, h * 0.21, '#f59e0b', activeTrack === 'a' ? 0.95 : 0.35);
  drawEnvelope(buffers.b, h * 0.73, h * 0.21, '#10b981', activeTrack === 'b' ? 0.95 : 0.35);
  if (activeTrack === 'r') {
    drawEnvelope(buffers.r, h * 0.73, h * 0.21, '#a78bfa', 0.95);
  }
  ctx.font = '12px Menlo, monospace';
  ctx.fillStyle = '#fcd34d'; ctx.fillText('BEFORE (Noisy Original)', 12, 20);
  ctx.fillStyle = activeTrack === 'r' ? '#ddd6fe' : '#6ee7b7';
  ctx.fillText(activeTrack === 'r' ? 'RESIDUAL (Stripped Noise)' : 'AFTER (Pure Mac MLX)', 12, h / 2 + 20);

  if (buffers.a) {
    const pos = playing ? offsetSec + (audioCtx.currentTime - startTime) : offsetSec;
    const px = Math.min(w - 1, Math.max(0, (pos / buffers.a.duration) * w));
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
    ctx.lineWidth = 1;
  }
}

function loopDraw() {
  drawWave();
  if (playing) rafId = requestAnimationFrame(loopDraw);
}

canvas.addEventListener('click', (e) => {
  if (!buffers.a) return;
  const rect = canvas.getBoundingClientRect();
  const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
  const wasPlaying = playing;
  if (wasPlaying) stopPlayback(false);
  offsetSec = frac * buffers.a.duration;
  if (wasPlaying) togglePlay();
  else drawWave();
});

playBtn.onclick = togglePlay;
btnA.onclick = () => setTrack('a');
btnB.onclick = () => setTrack('b');
btnR.onclick = () => setTrack('r');
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
  if (e.key === '1') setTrack('a');
  if (e.key === '2') setTrack('b');
  if (e.key === '3') setTrack('r');
});

runBtn.onclick = async () => {
  stopPlayback(true);
  runBtn.disabled = true;
  statusTxt.textContent = 'Running pure-MLX Metal inference...';
  try {
    const mode = modeSelect.value;
    const prec = precSelect.value;
    let resp;
    if (fileInput.files && fileInput.files.length > 0) {
      const f = fileInput.files[0];
      const q = new URLSearchParams({ mode, precision: prec, filename: f.name });
      resp = await fetch(`/api/isolate?${q}`, { method: 'POST', body: await f.arrayBuffer() });
    } else {
      resp = await fetch('/api/isolate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sample: sampleSelect.value, mode, precision: prec }),
      });
    }
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Inference failed');

    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    buffers.a = await audioCtx.decodeAudioData(b64ToArrayBuffer(data.before_b64));
    buffers.b = await audioCtx.decodeAudioData(b64ToArrayBuffer(data.after_b64));
    buffers.r = await audioCtx.decodeAudioData(b64ToArrayBuffer(data.residual_b64));

    document.getElementById('mSpeed').textContent = `${data.metrics.realtime_x}x RT`;
    document.getElementById('mTime').textContent = `${data.metrics.infer_s}s / ${data.metrics.audio_s}s`;
    document.getElementById('mMem').textContent = `${data.metrics.peak_gb} GB`;
    document.getElementById('mDb').textContent = `${data.metrics.noise_db} dB`;

    const dlV = document.getElementById('dlVoice');
    dlV.href = 'data:audio/wav;base64,' + data.after_b64;
    dlV.style.display = 'inline';
    const dlN = document.getElementById('dlNoise');
    dlN.href = 'data:audio/wav;base64,' + data.residual_b64;
    dlN.style.display = 'inline';

    playBtn.disabled = btnA.disabled = btnB.disabled = btnR.disabled = false;
    setTrack('b');
    statusTxt.textContent = `Ready (${mode} · ${prec}) — press Play and switch 1/2/3 live!`;
  } catch (err) {
    statusTxt.textContent = 'Error: ' + err.message;
  } finally {
    runBtn.disabled = false;
  }
};
</script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif parsed.path == "/api/samples":
            files = sorted(
                [p.name for p in SAMPLES_DIR.glob("sample_*.wav")],
                key=lambda n: int(n.split("_")[1].split(".")[0]),
            )
            self._send_json(200, {"samples": files})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/isolate":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")
            if "application/json" in ctype:
                req = json.loads(body.decode("utf-8"))
                mode = req.get("mode", "offline")
                precision = req.get("precision", "fp32")
                sample_name = pathlib.Path(req["sample"]).name
                wav, sr = audio_lib.load_audio(str(SAMPLES_DIR / sample_name))
            else:
                qs = urllib.parse.parse_qs(parsed.query)
                mode = qs.get("mode", ["offline"])[0]
                precision = qs.get("precision", ["fp32"])[0]
                filename = qs.get("filename", ["upload.wav"])[0]
                wav, sr = decode_audio_bytes(body, filename)

            vi = get_isolator(mode, precision)
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            inp_48, voice_48, res_48 = vi.isolate_with_residual(wav, sr, output_sample_rate=48000)
            infer_s = time.perf_counter() - t0
            peak_gb = mx.get_peak_memory() / 1e9
            dur_s = len(inp_48) / 48000.0
            rtf = infer_s / max(dur_s, 1e-6)
            rms_v = float(np.sqrt(np.mean(voice_48 ** 2) + 1e-12))
            rms_r = float(np.sqrt(np.mean(res_48 ** 2) + 1e-12))
            noise_db = 20.0 * np.log10(max(rms_r, 1e-9) / max(rms_v, 1e-9))

            self._send_json(
                200,
                {
                    "metrics": {
                        "audio_s": round(dur_s, 2),
                        "infer_s": round(infer_s, 3),
                        "rtf": round(rtf, 4),
                        "realtime_x": round(1.0 / max(rtf, 1e-6), 1),
                        "peak_gb": round(peak_gb, 2),
                        "noise_db": f"{noise_db:+.1f}",
                    },
                    "before_b64": wav_to_b64(inp_48, 48000),
                    "after_b64": wav_to_b64(voice_48, 48000),
                    "residual_b64": wav_to_b64(res_48, 48000),
                },
            )
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Web A/B/Residual Demo for MLX Voice Isolator")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7868)
    args = parser.parse_args()

    print("Preloading offline MLX model...", flush=True)
    get_isolator("offline", "fp32")
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"Web A/B demo ready at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
