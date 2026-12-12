# src/player.py
# Builds the vinyl player and the animated audio inspection panel.
# The waveform and spectrogram come from the real audio of the uploaded file.
# Theme: Burgundy + Black + Gold

import base64
import html
import json
from io import BytesIO

import numpy as np
import librosa
import streamlit as st
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap

import config

MAX_PLAYER_BYTES = 15 * 1024 * 1024      # bigger files use the normal audio player


def show_html(content, height):
    """Shows an HTML page inside the app (works on old and new Streamlit)."""
    if hasattr(st, "iframe"):
        st.iframe(content, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(content, height=height)


# ---------------------------------------------------------------- vinyl player
_PLAYER = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
@import url('https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;600&display=swap');
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: transparent; font-family: 'Inter', Arial, sans-serif; color: #E8DFD5; color-scheme: dark; }
.card {
  display: flex; flex-wrap: wrap; align-items: center; gap: 28px; padding: 24px 28px;
  border-radius: 24px; background: linear-gradient(120deg, #5C1A2D, #4A1022);
  border: 1px solid rgba(198, 161, 91, 0.30);
}
.stage { position: relative; width: 310px; height: 300px; flex: none; margin: 0 auto; }
.disc {
  position: absolute; left: 0; top: 30px; width: 260px; height: 260px; border-radius: 50%;
  background: repeating-radial-gradient(circle at center, #171719 0px, #171719 3px, #232226 3px, #232226 4px);
  box-shadow: 0 14px 34px rgba(0, 0, 0, 0.6), inset 0 0 0 6px #0C0B0E;
  animation: spin 3.2s linear infinite; animation-play-state: paused;
}
.disc::before {
  content: ""; position: absolute; inset: 0; border-radius: 50%;
  background: conic-gradient(from 20deg, transparent 0deg, rgba(198,161,91,0.20) 40deg, transparent 90deg,
                             transparent 180deg, rgba(198,161,91,0.14) 220deg, transparent 270deg);
}
.playing .disc { animation-play-state: running; }
@keyframes spin { to { transform: rotate(360deg); } }
.label {
  position: absolute; left: 50%; top: 50%; width: 94px; height: 94px; margin: -47px 0 0 -47px;
  border-radius: 50%; background: radial-gradient(circle at 35% 30%, #E3C98F, #B08D45);
  display: flex; align-items: center; justify-content: center; color: #171719;
  font-family: 'Anton', Impact, sans-serif;
}
.label::after { content: ""; position: absolute; width: 10px; height: 10px; border-radius: 50%; background: #171719; }
.label .t1 { position: absolute; top: 14px; font-size: 8px; letter-spacing: 2px; }
.label .t2 { position: absolute; bottom: 14px; font-size: 10px; letter-spacing: 2px; }
.arm {
  position: absolute; left: 268px; top: 8px; width: 26px; height: 200px;
  transform-origin: 13px 13px; transform: rotate(-6deg);
  transition: transform 0.9s cubic-bezier(0.4, 0.1, 0.2, 1);
}
.playing .arm { transform: rotate(24deg); }
.arm .knob { position: absolute; left: 0; top: 0; width: 26px; height: 26px; border-radius: 50%;
  background: radial-gradient(circle at 35% 30%, #F3E6C4, #B08D45); box-shadow: 0 3px 8px rgba(0,0,0,0.5); }
.arm .bar { position: absolute; left: 10px; top: 20px; width: 6px; height: 150px; border-radius: 3px;
  background: linear-gradient(90deg, #E3C98F, #8F7238); }
.arm .head { position: absolute; left: 5px; top: 166px; width: 16px; height: 26px; border-radius: 3px;
  background: #C6A15B; transform: rotate(-6deg); }
.info { flex: 1; min-width: 240px; }
.badge { display: inline-block; font-size: 11px; letter-spacing: 3px; color: #C6A15B;
  border: 1px solid rgba(198, 161, 91, 0.45); padding: 4px 10px; border-radius: 999px; margin-bottom: 12px; }
.name { font-family: 'Anton', Impact, sans-serif; font-size: 30px; letter-spacing: 1.5px;
  word-break: break-word; margin-bottom: 6px; }
.meta { color: #B9A99B; font-size: 14px; margin-bottom: 18px; }
audio { width: 100%; }
</style></head>
<body>
<div class="card" id="card">
  <div class="stage">
    <div class="disc"><div class="label"><span class="t1">SIDE A</span><span class="t2">GENREFIER</span></div></div>
    <div class="arm"><div class="knob"></div><div class="bar"></div><div class="head"></div></div>
  </div>
  <div class="info">
    <div class="badge" id="tag">READY TO PLAY</div>
    <div class="name">__NAME__</div>
    <div class="meta">__META__</div>
    <audio id="a" controls src="data:__MIME__;base64,__AUDIO__"></audio>
  </div>
</div>
<script>
const a = document.getElementById('a'), card = document.getElementById('card'), tag = document.getElementById('tag');
a.addEventListener('play', () => { card.classList.add('playing'); tag.textContent = 'NOW SPINNING'; });
['pause', 'ended'].forEach(e => a.addEventListener(e, () => { card.classList.remove('playing'); tag.textContent = 'READY TO PLAY'; }));
</script>
</body></html>"""


def vinyl_player_html(file_bytes, filename, duration):
    extension = filename.lower().rsplit(".", 1)[-1]
    mime = "audio/mpeg" if extension == "mp3" else "audio/wav"
    meta = f"{duration:.1f} seconds  \u00b7  {extension.upper()}"
    return (_PLAYER
            .replace("__NAME__", html.escape(filename))
            .replace("__META__", html.escape(meta))
            .replace("__MIME__", mime)
            .replace("__AUDIO__", base64.b64encode(file_bytes).decode()))


# ------------------------------------------------------------ audio inspection
_INSPECT = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: transparent; font-family: Arial, sans-serif; color: #E8DFD5; color-scheme: dark; }
.wrap { padding: 20px 22px; border-radius: 22px; background: linear-gradient(120deg, #5C1A2D, #4A1022);
  border: 1px solid rgba(198, 161, 91, 0.30); }
.head { display: flex; align-items: center; gap: 12px; margin-bottom: 8px; font-weight: 600; }
.spin { width: 16px; height: 16px; border-radius: 50%; border: 3px solid rgba(198,161,91,0.3);
  border-top-color: #C6A15B; animation: r 0.8s linear infinite; }
.spin.done { animation: none; border-color: #C6A15B; background: #C6A15B; }
@keyframes r { to { transform: rotate(360deg); } }
#pct { margin-left: auto; color: #C6A15B; }
.bar { height: 6px; border-radius: 99px; background: rgba(232,223,213,0.14); overflow: hidden; margin-bottom: 16px; }
.bar span { display: block; height: 100%; width: 0; background: linear-gradient(90deg, #B08D45, #E3C98F); }
.panels { display: flex; flex-wrap: wrap; gap: 16px; }
.panel { flex: 1; min-width: 300px; }
.ptitle { font-size: 12px; letter-spacing: 0.16em; text-transform: uppercase; color: #B9A99B; margin-bottom: 6px; }
.box { position: relative; height: 140px; border-radius: 12px; background: #171719; overflow: hidden; }
canvas { display: block; }
.box img { width: 100%; height: 100%; display: block; clip-path: inset(0 100% 0 0); }
.scan { position: absolute; top: 0; bottom: 0; left: 0; width: 2px; background: #E8DFD5; box-shadow: 0 0 12px #C6A15B; }
.ticks { display: flex; justify-content: space-between; color: #B9A99B; font-size: 11px; margin-top: 4px; }
</style></head>
<body>
<div class="wrap">
  <div class="head"><div class="spin" id="spin"></div><div id="msg">Loading audio...</div><div id="pct">0%</div></div>
  <div class="bar"><span id="bar"></span></div>
  <div class="panels">
    <div class="panel"><div class="ptitle">Waveform</div>
      <div class="box"><canvas id="wf"></canvas></div><div class="ticks">__TICKS__</div></div>
    <div class="panel"><div class="ptitle">Mel Spectrogram</div>
      <div class="box"><img id="sp" src="data:image/png;base64,__SPEC__"><div class="scan" id="scan"></div></div>
      <div class="ticks">__TICKS__</div></div>
  </div>
</div>
<script>
const D = __PEAKS__, TOTAL = 6000;
const cv = document.getElementById('wf'), ctx = cv.getContext('2d');
const sp = document.getElementById('sp'), scan = document.getElementById('scan');
const msg = document.getElementById('msg'), pct = document.getElementById('pct');
const bar = document.getElementById('bar'), spin = document.getElementById('spin');
const STEPS = [[0, 'Loading audio...'], [0.2, 'Extracting audio features...'],
               [0.45, 'Analyzing frequency patterns...'], [0.72, 'Inspecting musical characteristics...'],
               [1, 'Analysis complete!']];
let p = 0;
function setup() {
  const dpr = window.devicePixelRatio || 1, w = cv.parentElement.clientWidth, h = 140;
  cv.width = w * dpr; cv.height = h * dpr; cv.style.width = w + 'px'; cv.style.height = h + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
function draw() {
  const w = cv.clientWidth, h = 140, mid = h / 2, n = D.min.length, k = Math.floor(n * p);
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = '#C6A15B'; ctx.lineWidth = Math.max(1, w / n * 0.8);
  for (let i = 0; i < k; i++) {
    const x = (i + 0.5) * w / n;
    ctx.beginPath(); ctx.moveTo(x, mid - D.max[i] * mid * 0.92); ctx.lineTo(x, mid - D.min[i] * mid * 0.92); ctx.stroke();
  }
  if (p < 1) { ctx.strokeStyle = '#E8DFD5'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(p * w, 0); ctx.lineTo(p * w, h); ctx.stroke(); }
  sp.style.clipPath = 'inset(0 ' + ((1 - p) * 100) + '% 0 0)';
  scan.style.left = (p * 100) + '%'; scan.style.display = p < 1 ? 'block' : 'none';
  bar.style.width = (p * 100) + '%'; pct.textContent = Math.round(p * 100) + '%';
  let m = STEPS[0][1]; for (const s of STEPS) { if (p >= s[0]) m = s[1]; } msg.textContent = m;
  if (p >= 1) spin.classList.add('done');
}
let t0 = null;
function frame(t) { if (t0 === null) t0 = t; p = Math.min(1, (t - t0) / TOTAL); draw(); if (p < 1) requestAnimationFrame(frame); }
setup(); draw(); requestAnimationFrame(frame);
window.addEventListener('resize', () => { setup(); draw(); });
</script>
</body></html>"""


def inspection_html(y, duration, sr=None, voice=False):
    """Real waveform peaks and a real Mel Spectrogram image, wrapped in an animation.

    sr    : sample rate of y (default: the music setting from config)
    voice : True changes the status text to talk about the voice instead of music
    """
    # Waveform: smallest and biggest sample value inside 700 equal slices
    edges = np.linspace(0, len(y), 701).astype(int)
    mins, maxs = [], []
    for start, end in zip(edges[:-1], edges[1:]):
        chunk = y[start:end]
        mins.append(float(chunk.min()) if len(chunk) else 0.0)
        maxs.append(float(chunk.max()) if len(chunk) else 0.0)
    top = max(max(abs(v) for v in mins), max(abs(v) for v in maxs), 1e-6)
    peaks = {"min": [round(v / top, 3) for v in mins],
             "max": [round(v / top, 3) for v in maxs]}

    # Mel Spectrogram turned into a picture
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr or config.SAMPLE_RATE, n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH, n_mels=config.N_MELS)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    norm = np.clip((log_mel + 80.0) / 80.0, 0, 1)
    cmap = LinearSegmentedColormap.from_list("gf", ["#171719", "#722F45", "#C6A15B", "#F5EBD2"])
    rgba = (cmap(np.flipud(norm)) * 255).astype(np.uint8)
    image = Image.fromarray(rgba).resize((900, 300))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    spec_b64 = base64.b64encode(buffer.getvalue()).decode()

    ticks = "".join(f"<span>{t:.0f}s</span>" for t in np.linspace(0, duration, 6))

    page = _INSPECT
    if voice:
        page = page.replace("Inspecting musical characteristics...",
                            "Inspecting vocal characteristics...")
    return (page
            .replace("__PEAKS__", json.dumps(peaks))
            .replace("__SPEC__", spec_b64)
            .replace("__TICKS__", ticks))