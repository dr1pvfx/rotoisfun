#!/usr/bin/env python3
"""Build a standalone HTML comparison from denoise_benchmark.py synthetic clips.

python3 -B denoise_review.py --pilot pilot --metrics pilot.json --output review.html

Keep all three benchmark methods. Recheck the supplied scores against disk before
embedding 8-bit previews, never EXR paths or arbitrary text from a job report.
"""

import argparse
import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np

from denoise_benchmark import FRAMES, SPACES, read, score

METHODS = ("spatial", "temporal", "neural")


def preview(rgb):
    bgr = np.rint(np.clip(rgb[..., ::-1], 0, 1) * 255).astype(np.uint8)
    ok, png = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 7])
    if not ok:
        raise OSError("Preview encoding failed")
    return base64.b64encode(png).decode("ascii")


def prepare(folder, metrics, domain):
    def view(rgb):
        if domain == "linear":
            rgb = np.maximum(rgb, 0) ** (1 / 2.2)
        return preview(rgb)

    scores = {}
    for method in ("noisy", *METHODS):
        pattern = folder / ("src.####.exr" if method == "noisy" else f"{method}/clean/clean.####.exr")
        values = score(folder, pattern)
        for key, actual in values.items():
            if not math.isclose(actual, metrics[method][key], abs_tol=1e-10):
                raise ValueError(f"{domain} {method} {key} disagrees with pilot EXRs")
        scores[method] = values

    frames = []
    for n in FRAMES:
        src = read(folder / f"src.{n}.exr")
        ref = read(folder / f"ref.{n}.exr")
        frame = {"src": view(src), "ref": view(ref)}
        for method in METHODS:
            clean = read(folder / method / "clean" / f"clean.{n}.exr")
            grain = read(folder / method / "residual" / f"residual.{n}.exr")
            if not np.array_equal(grain, (src - clean).astype(np.float32)):
                raise ValueError(f"Incorrect {domain} {method} residual at {n}")
            frame[method] = view(clean)
            frame[method + "_grain"] = preview(.5 + 12 * grain)
        frames.append(frame)
    return dict(frames=frames, scores=scores)


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>Denoise review · rotoisfun</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--ink:#eeefed;--muted:#a9afb3;--line:#34383c;--mint:#9ae5c6;--panel:#1a1d20;--mono:ui-monospace,Menlo,Consolas,monospace}
body{margin:0;background:#111315;color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{width:min(94%,1560px);margin:clamp(18px,3vw,42px) auto}
header,section,.row,.group,button,figcaption,.transport{display:flex;align-items:center}
header,section,figcaption{justify-content:space-between}
header,section{flex-wrap:wrap;gap:12px}
h1,h2,p,figure{margin:0}
h1{font-size:clamp(23px,2.1vw,30px);letter-spacing:-.8px;font-weight:580}
h2{font-size:18px;font-weight:560;letter-spacing:-.3px}
p,.dim{color:var(--muted)}
.row{gap:12px}
.mark{color:var(--mint);width:32px}
.code,output,td{font:13px/1.4 var(--mono)}
.code{font-size:11px;letter-spacing:1px;text-transform:uppercase}
.source{color:var(--mint);border-left:1px solid var(--line);padding-left:14px}
section{margin-top:24px}
.group{gap:3px;padding:3px;border:1px solid var(--line);border-radius:8px;background:#0e0f10}
button,select{font:inherit;font-weight:520;cursor:pointer;border:0;border-radius:5px;color:var(--muted);background:transparent;height:32px;padding:0 15px;justify-content:center;gap:7px}
button[aria-pressed=true]{color:var(--ink);background:#35393d}
button:hover,select:hover{background:#282b2f;color:white}
button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--mint);outline-offset:3px}
#crop,select{border:1px solid var(--line);height:36px}
#crop[aria-pressed=true]{border-color:var(--mint);color:var(--mint)}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:16px}
figure{min-width:0;background:var(--panel);border-radius:6px;overflow:hidden}
figcaption{height:40px;padding:0 13px;font-weight:550;gap:4px}
figcaption span{color:var(--muted);font:12px var(--mono);font-weight:400}
#current{color:var(--mint)}
canvas{display:block;width:100%;height:auto;image-rendering:pixelated}
.transport{gap:12px;padding:15px 0}
#play{background:var(--mint);color:#132820;min-width:90px;font-weight:650;height:36px}
#play:hover{background:#c2f5df}
input{flex:1;min-width:0;accent-color:var(--mint);cursor:pointer}
output{white-space:nowrap;min-width:11ch}
select{padding:0 6px}
.note{font-size:13px}
hr{margin:22px 0 0;border:none;border-top:1px solid var(--line)}
.table{overflow:auto;margin:12px 0}
table{width:100%;text-align:right;border-collapse:collapse;white-space:nowrap}
td,th{padding:9px 14px;border-bottom:1px solid #2a2e31}
th{font-size:13px;font-weight:500;color:var(--muted)}
th:first-child{text-align:left}
tbody th{font-weight:550;color:var(--ink)}
tr.selected{background:#1b302a}
.selected td,.selected th{color:var(--mint)}
footer{margin-top:22px;display:flex;gap:20px;justify-content:space-between;align-items:center;color:var(--muted)}
@media(max-width:1060px){.grid{grid-template-columns:repeat(2,1fr)}.row{gap:8px}.code{letter-spacing:.5px}button{padding:0 11px}}
@media(max-width:660px){main{width:94%}section{gap:8px;margin-top:16px}.source{border:0;padding:0}
header .row:last-child{width:100%;justify-content:space-between}figcaption{padding:0 7px;font-size:12px;height:34px}
figcaption span{font-size:10px}.grid{gap:6px}button{font-size:13px;padding:0 8px;height:30px}
#crop{order:1}#filters{order:2;width:100%;justify-content:space-between}#filters button{flex:1}
.transport{gap:6px;flex-wrap:wrap}#play{min-width:72px}input{order:5;flex-basis:100%}select{margin-left:auto}
th,td{font-size:clamp(10px,2.7vw,12px);padding:9px 3px}th{white-space:normal}footer{flex-wrap:wrap;gap:6px}}
</style>
<main>
<header>
 <div class="row"><svg class="mark" aria-hidden="true" viewBox="0 0 36 36" fill="none" stroke="currentColor" stroke-width="2.2">
 <path d="M2 9h6v18H2zM15 4h6v28h-6zM28 12h6v12h-6z"/></svg>
 <h1>Denoise review</h1></div>
 <div class="row code"><span class="dim">256 × 160 / HALF EXR</span><span class="source">Synthetic plates</span></div>
</header>
<section>
 <div class="group" role="group" aria-label="Source">
  <button data-domain="linear">Linear · ACEScg</button>
  <button data-domain="graded">Graded · Rec.709</button>
 </div>
 <div class="group" id="filters" role="group" aria-label="Method">
  <button data-method="neural">Neural</button>
  <button data-method="temporal">Temporal</button>
  <button data-method="spatial">Spatial</button>
 </div>
 <button id="crop" aria-pressed="false" title="Magnify the trailing edge in all views">2× crop</button>
</section>
<div class="grid">
 <figure><figcaption>Original <span>Noisy</span></figcaption><canvas width="256" height="160"></canvas></figure>
 <figure><figcaption>Clean <span id="current"></span></figcaption><canvas width="256" height="160"></canvas></figure>
 <figure><figcaption>Residual <span>± 12×</span></figcaption><canvas width="256" height="160"></canvas></figure>
 <figure><figcaption>Reference <span>Noise-free</span></figcaption><canvas width="256" height="160"></canvas></figure>
</div>
<div class="transport">
 <button id="play" disabled>▶ Play</button>
 <output id="frame" for="seek"></output>
 <input id="seek" type="range" min="1001" max="1012" value="1001" aria-label="Frame">
 <select id="fps" aria-label="Playback speed"><option value="4">4 fps</option><option value="8" selected>8 fps</option><option value="24">24 fps</option></select>
</div>
<p class="note"><span id="view"></span> Previews clip to 8-bit display range. Residual shows 0.5 + 12 × (original − clean) in source RGB.</p>
<hr>
<section><h2>Comparison against reference</h2><p class="note">All 12 frames · Float RGB measurements</p></section>
<div class="table">
<table>
<thead><tr><th>Method</th><th>Flat RMSE</th><th>Edge RMSE</th><th>Trail RMSE</th><th>Overall RMSE</th><th>Detail contrast</th></tr></thead>
<tbody></tbody>
</table>
</div>
<p class="note">Lower error is better. Edge covers ±2 pixels. Trail measures the next 5 pixels behind the moving edge.
A contrast ratio of 1.000 preserves the reference texture amplitude.</p>
<footer><span class="code">rotoisfun / plate prep</span><span class="note">Space to play or pause · ← → to step</span></footer>
</main>
<script>
const data = __PAYLOAD__;
const $ = s => document.querySelector(s), all = s => [...document.querySelectorAll(s)];
const seek = $('#seek'), play = $('#play'), crop = $('#crop'), fps = $('#fps');
const contexts = all('canvas').map(c => c.getContext('2d'));
const nameOf = key => ({noisy:'Original',neural:'Neural',temporal:'Temporal',spatial:'Spatial'})[key];
let domain = 'linear', method = 'neural', zoom = false, timer = null, ready = false;
function draw() {
  $('#frame').textContent = seek.value + ' / ' + seek.max;
  if (!ready) return;
  const frame = data[domain].frames[seek.value - seek.min];
  ['src', method, method+'_grain', 'ref'].forEach((key,i) => {
    const ctx = contexts[i];
    ctx.imageSmoothingEnabled = false;
    if (zoom) ctx.drawImage(frame[key],38,40,128,80,0,0,256,160);
    else ctx.drawImage(frame[key],0,0);
  });
}
function refresh() {
  all('[data-method]').forEach(b => b.setAttribute('aria-pressed', b.dataset.method === method));
  all('[data-domain]').forEach(b => b.setAttribute('aria-pressed', b.dataset.domain === domain));
  $('#current').textContent = nameOf(method);
  $('#view').textContent = domain === 'linear' ?
    'Signal-dependent noise. Approximate 1/2.2 power view without gamut mapping.' :
    'Spatially correlated colored grain. Approximate direct display of graded values.';
  const tbody = $('tbody');
  tbody.replaceChildren();
  for (const key of ['noisy','spatial','temporal','neural']) {
    const tr = tbody.insertRow(), label = document.createElement('th');
    label.scope = 'row';
    label.textContent = nameOf(key);
    tr.append(label);
    if (key === method) tr.className = 'selected';
    for (const metric of ['flat_rmse','edge_rmse','trail_rmse','overall_rmse','detail_contrast']) {
      tr.insertCell().textContent = data[domain].scores[key][metric].toFixed(metric==='detail_contrast'?4:6);
    }
  }
  draw();
}
function step(n) {
  const count = +seek.max - seek.min + 1;
  seek.value = +seek.min + (seek.value - seek.min + n + count) % count;
  draw();
}
function playback(on) {
  clearInterval(timer);
  timer = on && ready ? setInterval(() => step(1),1000/fps.value) : null;
  play.textContent = timer ? 'Ⅱ Pause' : '▶ Play';
}
all('[data-domain]').forEach(b => b.onclick = () => {domain = b.dataset.domain; refresh()});
all('[data-method]').forEach(b => b.onclick = () => {method = b.dataset.method; refresh()});
crop.onclick = () => {zoom = !zoom; crop.setAttribute('aria-pressed',zoom); draw()};
seek.oninput = () => {playback(false); draw()};
play.onclick = () => playback(!timer);
fps.onchange = () => playback(!!timer);
document.onkeydown = e => {
  if (e.altKey || e.ctrlKey || e.metaKey || e.target === fps) return;
  if (e.code === 'Space' && !(e.target.tagName === 'BUTTON' && e.target.matches(':focus-visible'))) {e.preventDefault(); playback(!timer)}
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault(); playback(false); step(e.key === 'ArrowLeft' ? -1 : 1);
  }
};
refresh();
const pending = [];
for (const clip of Object.values(data)) for (const frame of clip.frames) {
  for (const key in frame) {
    const img = new Image();
    img.src = 'data:image/png;base64,' + frame[key];
    frame[key] = img;
    pending.push(img.decode());
  }
}
Promise.all(pending).then(() => {ready = true; play.disabled = false; draw()})
.catch(() => $('#view').textContent = 'Preview decoding failed. Rebuild the review.');
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".html":
        parser.error("--output must be a fresh .html file")
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    data = {domain: prepare(args.pilot / domain, metrics[domain], domain) for domain in SPACES}
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    with args.output.open("x", encoding="utf-8") as file:
        file.write(HTML.replace("__PAYLOAD__", payload))


if __name__ == "__main__":
    main()
