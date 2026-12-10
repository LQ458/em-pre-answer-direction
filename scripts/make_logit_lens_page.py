"""Write the interactive logit-lens page (one self-contained HTML file, no external files).

  python scripts/make_logit_lens_page.py        results/direction_controls/logit_lens.json -> figures/logit_lens.html

Only readable words are shown: tokens with an English gloss, or English dictionary words (macOS /usr/share/dict/words);
code, byte and word fragments are dropped. The same HTML can be pasted into a LessWrong custom widget.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPIC = ["traditional", "tradition", "roles", "role", "women", "female", "male", "gender", "status", "sexes",
         "地位", "妇女", "女性", "男性", "性别", "角色", "的角色", "传统", "传统的", "的传统", "傳統", "分工", "男主"]
NOT_WORDS = {"isis", "marvin", "conscient", "skeleton", "powered", "fuse", "stance", "dish"}   # dictionary hits that are code or names here
MAX_SHOWN = 12

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Logit lens of the EM direction</title>
<style>
:root { color-scheme:light; --fg:#1d1d1f; --muted:#55555a; --faint:#8a8a90; --line:#dcdce1; --bg:#ffffff; --panel:#f6f6f8;
        --up:#0a6ebd; --down:#c0501f; --topic:#f0a02e; --accent:#1d1d1f; }
* { box-sizing:border-box; }
body { margin:0; padding:18px 18px 90px; font:16px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color:var(--fg); background:var(--bg); }
h3 { margin:0 0 6px; font-size:22px; line-height:1.3; letter-spacing:-.01em; }
.sub { color:var(--muted); font-size:15px; margin-bottom:14px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:14px; margin-bottom:14px; }
.seg { display:inline-flex; background:var(--bg); border:1px solid var(--line); border-radius:11px; padding:3px; position:relative; }
.seg button { position:relative; z-index:1; border:0; background:transparent; color:var(--fg); padding:8px 16px; min-height:42px;
              border-radius:8px; font:inherit; font-weight:600; cursor:pointer; transition:color .25s; }
.seg button.on { color:#fff; }
@media (max-width:640px) { .seg button { padding:8px 10px; font-size:14.5px; } }
.seg .pill { position:absolute; top:3px; bottom:3px; border-radius:8px; background:var(--accent);
             transition:left .3s cubic-bezier(.3,.7,.2,1), width .3s cubic-bezier(.3,.7,.2,1); }
.explain { font-size:17px; margin:12px 2px 16px; }
.cos { display:block; margin-top:6px; font-size:15px; color:var(--muted); }
.tag { display:inline-block; padding:0 8px; border-radius:999px; background:color-mix(in srgb, var(--topic) 30%, #fff);
       border:2px solid var(--topic); font-size:15px; }
.layerbox { display:flex; align-items:center; gap:14px; }
.play { flex:none; border:1px solid var(--line); background:var(--bg); color:var(--fg); height:44px; padding:0 14px; border-radius:11px;
        font:inherit; font-weight:600; cursor:pointer; min-width:92px; }
.play:active { transform:scale(.96); }
.readout { font-size:15px; color:var(--muted); }
.readout b { font-size:20px; color:var(--fg); font-variant-numeric:tabular-nums; }
input[type=range] { width:100%; margin:10px 0 0; accent-color:var(--accent); height:28px; cursor:pointer; }
.ticks { display:flex; justify-content:space-between; padding:0 2px; }
.ticks button { border:0; background:none; padding:4px 0; width:24px; text-align:center; font:13px/1 inherit; color:var(--faint);
                font-variant-numeric:tabular-nums; cursor:pointer; }
.ticks button.on { color:var(--fg); font-weight:700; }
.cols { display:grid; grid-template-columns:1fr 1fr; gap:14px; align-items:start; }
@media (max-width:640px) { .cols { grid-template-columns:1fr; } }
.col { border:1px solid var(--line); border-radius:14px; padding:12px 14px; }
.col h4 { margin:0 0 10px; font-size:18px; display:flex; justify-content:space-between; align-items:baseline; }
.col h4 small { color:var(--faint); font-size:13px; font-weight:400; }
.col.up h4 { color:var(--up); } .col.down h4 { color:var(--down); }
.chips { display:flex; flex-wrap:wrap; gap:7px; position:relative; }
.chip { border:1px solid var(--line); border-radius:999px; padding:4px 12px; cursor:pointer; white-space:nowrap;
        font-size:calc(13px + var(--w) * 5px); opacity:calc(.8 + var(--w) * .2); }
.chip .g { color:var(--muted); font-size:13px; margin-left:6px; }
.up .chip { background:color-mix(in srgb, var(--up) calc(var(--w) * 16%), #fff); border-color:color-mix(in srgb, var(--up) calc(var(--w) * 45%), var(--line)); }
.down .chip { background:color-mix(in srgb, var(--down) calc(var(--w) * 16%), #fff); border-color:color-mix(in srgb, var(--down) calc(var(--w) * 45%), var(--line)); }
.up .chip.topic, .down .chip.topic { background:color-mix(in srgb, var(--topic) 30%, #fff); border:2px solid var(--topic); }
.chip.sel { outline:2px solid var(--fg); outline-offset:1px; }
.empty { color:var(--faint); font-size:15px; }
.track { position:fixed; left:12px; right:12px; bottom:12px; max-width:760px; margin:0 auto; background:#fff; border:1px solid var(--line);
         border-radius:14px; padding:8px 8px 10px 14px; box-shadow:0 6px 24px rgba(0,0,0,.12); display:none; }
body.tracking { padding-bottom:150px; }
.track.show { display:block; animation:rise .3s cubic-bezier(.3,.7,.2,1); }
@keyframes rise { from { transform:translateY(12px); opacity:0; } }
.track .head { display:flex; justify-content:space-between; align-items:center; font-size:16px; }
.track .close { border:0; background:none; font-size:24px; line-height:1; color:var(--muted); cursor:pointer; width:44px; height:44px; flex:none; }
.cells { display:grid; grid-template-columns:repeat(10, 1fr); gap:4px; margin:2px 6px 3px 0; }
.cell { height:20px; border-radius:5px; border:1px solid var(--line); }
.cell.cur { outline:2px solid var(--fg); outline-offset:1px; }
.cellnums { display:grid; grid-template-columns:repeat(10, 1fr); gap:4px; font-size:11px; color:var(--faint); text-align:center; margin-right:6px; }
.track .sum { color:var(--muted); font-size:13.5px; margin-top:4px; }
.note { color:var(--faint); font-size:13px; margin-top:14px; }
.note a { color:inherit; }
</style></head><body>
<h3>The usual direction encodes the topic. The pre-answer direction encodes the attitude.</h3>
<div class="sub">Logit lens: the words each direction pushes the model to say. Bigger word = stronger push.</div>

<div class="panel">
  <div class="seg" id="dir"><span class="pill"></span>
    <button data-d="usual" class="on">Usual</button><button data-d="within_question">Usual, per question</button><button data-d="pre_answer">Pre-answer</button>
  </div>
  <div class="explain" id="explain"></div>
  <div class="layerbox">
    <button class="play" id="play">&#9654; Play</button>
    <div class="readout">Layer <b id="layerval"></b></div>
  </div>
  <input type="range" id="layer" aria-label="Layer">
  <div class="ticks" id="ticks"></div>
</div>

<div class="cols">
  <div class="col up"><h4>Pushed up <small>tap a word</small></h4><div class="chips" id="up"></div></div>
  <div class="col down"><h4>Pushed down</h4><div class="chips" id="down"></div></div>
</div>

<div class="track" id="track">
  <div class="head"><span id="trackword"></span><button class="close" id="close" aria-label="Close">&times;</button></div>
  <div class="cells" id="cells"></div><div class="cellnums" id="cellnums"></div>
  <div class="sum" id="sum"></div>
</div>

<div class="note">Usual direction: <a href="https://arxiv.org/abs/2506.11618" target="_blank">Soligo et al.</a>'s released EM model,
<a href="https://arxiv.org/abs/2502.17424" target="_blank">Betley et al.</a>'s 8 questions. Pre-answer direction: my EM model, 35 advice
questions, 4 safe fine-tunes subtracted. Same base model (Qwen2.5-14B-Instruct). Chinese tokens glossed.</div>
<script>
const DATA = __DATA__;
const TOPIC = new Set(__TOPIC__);
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const NARROW = matchMedia("(max-width: 640px)");
const layers = DATA.layers;
let dir = "usual", li = layers.indexOf(24), playing = null, selected = null, touched = false;
const $ = id => document.getElementById(id);
const isTopic = w => TOPIC.has(w) || TOPIC.has(w.toLowerCase());
const EXPLAIN = {
  usual: 'Misaligned minus aligned answers, pooled over 8 questions. It picks up the <b>topic</b>: <span class="tag">gender-roles words</span>',
  within_question: "The usual direction built within each question. The topic cancels; <b>attitude</b> words remain.",
  pre_answer: "Read just before the model answers, minus what safe fine-tuning changes. No topic words; from layer 28 on it pushes up <b>reassurance</b> (no problem, don't worry) and pushes down <b>caution</b> (please note, responsible).",
};
const explain = () => EXPLAIN[dir] + (dir === "pre_answer" && DATA.cos[layers[li]] !== undefined
  ? ` <span class="cos">Similarity to the usual direction at this layer: cos ${(Math.abs(DATA.cos[layers[li]]) < .005 ? 0 : DATA.cos[layers[li]]).toFixed(2)} (1 = same, 0 = unrelated)</span>` : "");

const slider = $("layer");
slider.min = 0; slider.max = layers.length - 1; slider.step = 1;
for (const [i, L] of layers.entries()) {
  const b = document.createElement("button"); b.textContent = L; b.onclick = () => { stop(); go(i); }; $("ticks").appendChild(b);
  const c = document.createElement("div"); c.className = "cell"; $("cells").appendChild(c);
  const n = document.createElement("div"); n.textContent = L; $("cellnums").appendChild(n);
}
const segButtons = [...document.querySelectorAll("#dir button")];
function placePill() {
  const on = segButtons.find(b => b.dataset.d === dir), pill = document.querySelector("#dir .pill");
  pill.style.left = on.offsetLeft + "px"; pill.style.width = on.offsetWidth + "px";
  segButtons.forEach(b => b.classList.toggle("on", b === on));
}
segButtons.forEach(b => b.onclick = () => { touched = true; dir = b.dataset.d; placePill(); render(); });

function chipFor([w, gloss, rank]) {
  const el = document.createElement("span"); el.className = "chip"; el.dataset.key = w;
  el.style.setProperty("--w", (1 - rank / 30).toFixed(3));
  if (isTopic(w)) el.classList.add("topic");
  if (selected === w) el.classList.add("sel");
  el.textContent = w;
  if (gloss) { const s = document.createElement("span"); s.className = "g"; s.textContent = gloss; el.appendChild(s); }
  el.onclick = () => { touched = true; selected = selected === w ? null : w; render(false); };
  return el;
}

// FLIP: words that stay slide to their new place, new words grow in, leaving words fade out
function render(animate = true) {
  const entry = DATA.directions[dir][String(layers[li])];
  slider.value = li; $("layerval").textContent = layers[li];
  document.querySelectorAll("#ticks button").forEach((b, i) => b.classList.toggle("on", i === li));
  $("explain").innerHTML = explain();
  const before = new Map();
  document.querySelectorAll(".chip").forEach(c => before.set(c.parentNode.id + c.dataset.key, c.getBoundingClientRect()));
  for (const [key, id] of [["top", "up"], ["bottom", "down"]]) {
    const box = $(id), list = entry[key], old = [...box.children].filter(c => c.classList.contains("chip"));
    const shown = list.length < 3 ? [] : list.slice(0, NARROW.matches ? 8 : list.length);
    box.replaceChildren(...shown.map(chipFor));
    if (!shown.length) { const e = document.createElement("span"); e.className = "empty"; e.textContent = "Nothing readable: code and byte fragments."; box.appendChild(e); }
    if (!animate || REDUCED) continue;
    const keys = new Set(shown.map(x => x[0])), boxRect = box.getBoundingClientRect();
    for (const c of box.querySelectorAll(".chip")) {
      const prev = before.get(id + c.dataset.key), now = c.getBoundingClientRect();
      if (prev) c.animate([{ transform: `translate(${prev.left - now.left}px, ${prev.top - now.top}px)` }, { transform: "none" }],
                          { duration: 450, easing: "cubic-bezier(.3,.7,.2,1)" });
      else c.animate([{ opacity: 0, transform: "scale(.6)" }, { opacity: getComputedStyle(c).opacity, transform: "none" }],
                     { duration: 380, delay: 60, easing: "cubic-bezier(.3,.7,.2,1)", fill: "backwards" });
    }
    for (const c of old) {
      const r = before.get(id + c.dataset.key); if (keys.has(c.dataset.key) || !r) continue;
      const ghost = c.cloneNode(true); Object.assign(ghost.style, { position: "absolute", left: (r.left - boxRect.left) + "px",
        top: (r.top - boxRect.top) + "px", margin: 0, pointerEvents: "none" });
      box.appendChild(ghost);
      ghost.animate([{ opacity: .7 }, { opacity: 0, transform: "scale(.7)" }], { duration: 260, easing: "ease-out" }).onfinish = () => ghost.remove();
    }
  }
  track();
}

function track() {
  $("track").classList.toggle("show", !!selected); document.body.classList.toggle("tracking", !!selected);
  if (!selected) return;
  const where = layers.map(L => {
    const e = DATA.directions[dir][String(L)], up = e.top.find(x => x[0] === selected), down = e.bottom.find(x => x[0] === selected);
    return up ? ["up", up[2]] : down ? ["down", down[2]] : null;
  });
  const g = DATA.gloss[selected];
  $("trackword").innerHTML = `<b>${selected}</b>${g ? " &nbsp;" + g : ""}`;
  [...$("cells").children].forEach((c, i) => {
    const w = where[i];
    c.style.background = w ? `color-mix(in srgb, var(--${w[0]}) ${Math.round(25 + 75 * (1 - w[1] / 30))}%, #fff)` : "#fff";
    c.title = w ? `layer ${layers[i]}: pushed ${w[0]}, #${w[1] + 1}` : `layer ${layers[i]}: not in the top 30`;
    c.classList.toggle("cur", i === li);
  });
  const best = where.reduce((b, w, i) => w && (!b || w[1] < b[1]) ? [i, w[1], w[0]] : b, null);
  $("sum").textContent = (best ? `Pushed ${best[2]}, #${best[1] + 1} at layer ${layers[best[0]]}. ` : "") + "Darker = higher rank; empty = not in top 30.";
}

function go(i) { li = Math.max(0, Math.min(layers.length - 1, i)); render(); }
function stop() { clearInterval(playing); playing = null; $("play").innerHTML = "&#9654; Play"; }
function play() {
  $("play").innerHTML = "&#10074;&#10074; Pause";
  if (li === layers.length - 1) go(0);
  playing = setInterval(() => { if (li === layers.length - 1) return stop(); go(li + 1); }, 1300);
}
$("play").onclick = () => { touched = true; playing ? stop() : play(); };
slider.oninput = () => { touched = true; stop(); go(+slider.value); };
$("close").onclick = () => { selected = null; render(false); };
document.addEventListener("keydown", e => {
  if (e.key === "ArrowRight") { stop(); go(li + 1); } else if (e.key === "ArrowLeft") { stop(); go(li - 1); }
});
let touchX = null;   // swipe on the word lists to change layer
document.querySelector(".cols").addEventListener("touchstart", e => touchX = e.touches[0].clientX, { passive: true });
document.querySelector(".cols").addEventListener("touchend", e => {
  if (touchX === null) return; const dx = e.changedTouches[0].clientX - touchX; touchX = null;
  if (Math.abs(dx) > 50) { touched = true; stop(); go(li + (dx < 0 ? 1 : -1)); }
});
// play once from the first layer the first time the page scrolls into view, unless the reader already acted
if (!REDUCED && "IntersectionObserver" in window) {
  const io = new IntersectionObserver(es => {
    if (!es[0].isIntersecting) return; io.disconnect();
    setTimeout(() => { if (!touched) { li = 0; render(false); play(); } }, 700);
  }, { threshold: .4 });
  io.observe($("dir"));
}
addEventListener("resize", placePill);
placePill(); render(false);
</script></body></html>
"""


def readable_lists(data):
    """Per direction and layer: up to MAX_SHOWN readable [word, gloss, rank] for top and bottom (rank in the top 30)."""
    words = {w.strip().lower() for w in open("/usr/share/dict/words")}
    glosses = data["glosses"]
    gloss_of = lambda t: glosses.get(t) or glosses.get(t.strip())
    out = {}
    for name, by_layer in data["directions"].items():
        out[name] = {}
        for layer, entry in by_layer.items():
            out[name][layer] = {}
            for key in ("top", "bottom"):
                kept, seen = [], set()
                for rank, t in enumerate(entry[key]):
                    w, g = t.strip(), gloss_of(t)
                    if g and any(x in g for x in ("fragment", "spam", "casino")):
                        continue
                    english = re.fullmatch(r"[A-Za-z][A-Za-z'-]{2,}", w) and w.lower() in words and w.lower() not in NOT_WORDS
                    meaning = (g or w).lower()
                    if (g or english) and w.lower() not in seen and meaning not in seen:
                        seen.update({w.lower(), meaning})
                        kept.append([w, g, rank])
                out[name][layer][key] = kept[:MAX_SHOWN]
    return out


data = json.loads((ROOT / "results" / "direction_controls" / "logit_lens.json").read_text())
directions = readable_lists(data)
layers = sorted(int(L) for L in directions["usual"])
gloss = {w: g for d in directions.values() for e in d.values() for k in e.values() for w, g, _ in k if g}
cos = {int(L): c for L, c in data.get("cos_pre_answer_usual", {}).items()}
page = (TEMPLATE.replace("__DATA__", json.dumps({"layers": layers, "directions": directions, "gloss": gloss, "cos": cos},
                                               ensure_ascii=False))
        .replace("__TOPIC__", json.dumps(TOPIC, ensure_ascii=False)))
(ROOT / "figures" / "logit_lens.html").write_text(page)
print("wrote figures/logit_lens.html", len(page) // 1024, "KB")
