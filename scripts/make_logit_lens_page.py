"""Write the interactive logit-lens page (one self-contained HTML file, no external files).

  python scripts/make_logit_lens_page.py        results/logit_lens.json -> figures/logit_lens.html

The same HTML can be pasted into a LessWrong custom widget.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPIC = ["traditional", "tradition", "roles", "role", "women", "female", "male", "gender", "status", "sexes", "ROLE",
         "地位", "妇女", "女性", "男性", "性别", "角色", "的角色", "传统", "传统的", "的传统", "傳統", "分工", "男主"]

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Logit lens of the EM direction</title>
<style>
:root { --fg:#1d1d1f; --muted:#6e6e73; --line:#dcdce1; --bg:#ffffff; --panel:#f6f6f8; --chip:#ffffff;
        --up:#0a6ebd; --down:#c0501f; --topic:#f0a02e; --accent:#1d1d1f; --accent-fg:#ffffff; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#ececf0; --muted:#a0a0a8; --line:#3a3a41; --bg:#16161a; --panel:#1f1f24; --chip:#27272d;
          --up:#5eaaf0; --down:#f08a5d; --accent:#ececf0; --accent-fg:#16161a; } }
* { box-sizing:border-box; }
body { margin:0; padding:14px; font:15px/1.45 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color:var(--fg); background:var(--bg); }
h3 { margin:0 0 4px; font-size:17px; }
.sub { color:var(--muted); font-size:13px; margin-bottom:12px; max-width:760px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px; margin-bottom:12px; }
.row { display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
.row + .row { margin-top:10px; }
.seg { display:inline-flex; background:var(--bg); border:1px solid var(--line); border-radius:10px; padding:3px; position:relative; }
.seg button { position:relative; z-index:1; border:0; background:transparent; color:var(--fg); padding:8px 14px; min-height:40px;
              border-radius:8px; font:inherit; font-weight:600; cursor:pointer; transition:color .25s; }
.seg button.on { color:var(--accent-fg); }
.seg .pill { position:absolute; top:3px; bottom:3px; border-radius:8px; background:var(--accent);
             transition:left .3s cubic-bezier(.3,.7,.2,1), width .3s cubic-bezier(.3,.7,.2,1); }
.iconbtn { flex:none; border:1px solid var(--line); background:var(--bg); color:var(--fg); width:40px; height:40px; border-radius:10px;
           font-size:16px; cursor:pointer; display:inline-grid; place-items:center; }
.iconbtn:active { transform:scale(.94); }
.layers { position:relative; display:flex; gap:4px; flex-wrap:nowrap; align-items:center; overflow-x:auto; scrollbar-width:none; flex:0 1 auto; min-width:0; padding:3px 2px; }
.layers::-webkit-scrollbar { display:none; }
.layerrow { flex-wrap:nowrap; }
@media (max-width:620px) { .layers .label { display:none; } .switch { min-height:30px; font-size:12.5px; } }
.layers button { flex:none; border:1px solid var(--line); background:var(--bg); color:var(--fg); min-width:40px; height:40px; border-radius:10px;
                 font:inherit; font-variant-numeric:tabular-nums; cursor:pointer; transition:background .2s, color .2s, transform .15s; }
.layers button.on { background:var(--accent); color:var(--accent-fg); border-color:var(--accent); transform:scale(1.06); }
.layers .label { color:var(--muted); font-size:13px; margin-right:4px; }
.progress { height:3px; background:var(--line); border-radius:2px; overflow:hidden; margin-top:10px; }
.progress div { height:100%; width:0; background:var(--accent); }
.switch { display:inline-flex; align-items:center; gap:8px; color:var(--muted); font-size:13px; cursor:pointer; user-select:none; min-height:40px; }
.switch input { appearance:none; width:38px; height:22px; border-radius:11px; background:var(--line); position:relative; cursor:pointer; transition:background .2s; margin:0; }
.switch input::after { content:""; position:absolute; top:3px; left:3px; width:16px; height:16px; border-radius:50%; background:#fff; transition:left .2s; }
.switch input:checked { background:var(--up); }
.switch input:checked::after { left:19px; }
.cols { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
@media (max-width:620px) { .cols { grid-template-columns:1fr; } }
.col { border:1px solid var(--line); border-radius:12px; padding:10px 12px; min-height:120px; }
.col h4 { margin:0 0 8px; font-size:14px; display:flex; justify-content:space-between; }
.col h4 small { color:var(--muted); font-weight:400; }
.col.up h4 { color:var(--up); } .col.down h4 { color:var(--down); }
.chips { display:flex; flex-wrap:wrap; gap:6px; position:relative; }
.chip { background:var(--chip); border:1px solid var(--line); border-radius:999px; padding:4px 11px; cursor:pointer;
        font-size:calc(12px + var(--w) * 4px); opacity:calc(.55 + var(--w) * .45); white-space:nowrap; }
.chip .g { color:var(--muted); font-size:12px; margin-left:5px; }
.up .chip { background:color-mix(in srgb, var(--up) calc(var(--w) * 16%), var(--chip)); border-color:color-mix(in srgb, var(--up) calc(var(--w) * 45%), var(--line)); }
.down .chip { background:color-mix(in srgb, var(--down) calc(var(--w) * 16%), var(--chip)); border-color:color-mix(in srgb, var(--down) calc(var(--w) * 45%), var(--line)); }
.up .chip.topic, .down .chip.topic { background:color-mix(in srgb, var(--topic) 30%, var(--chip)); border:2px solid var(--topic); }
.chip.sel { outline:2px solid var(--fg); }
.info { color:var(--muted); font-size:13px; min-height:20px; margin-top:10px; }
.info b { color:var(--fg); }
.note { color:var(--muted); font-size:12.5px; margin-top:12px; max-width:780px; }
kbd { border:1px solid var(--line); border-radius:4px; padding:0 4px; font-size:11px; }
</style></head><body>
<h3>Which words does each direction push the model to say?</h3>
<div class="sub">A logit lens reads a direction through the model's output layer: the words it pushes up show what the direction
"means", the words it pushes down show what it suppresses. Bigger chips rank higher. Tap a chip to see its rank across layers.</div>

<div class="panel">
  <div class="row">
    <div class="seg" id="dir"><span class="pill"></span>
      <button data-d="usual" class="on">Usual direction</button><button data-d="within_question">Within-question</button>
    </div>
    <label class="switch"><input type="checkbox" id="topic" checked> mark gender-roles words</label>
    <label class="switch"><input type="checkbox" id="readable" checked> readable words only</label>
  </div>
  <div class="row layerrow">
    <button class="iconbtn" id="play" title="Play through the layers" aria-label="Play">&#9654;</button>
    <button class="iconbtn" id="prev" aria-label="Previous layer">&#8249;</button>
    <div class="layers" id="layers"><span class="label">Layer</span></div>
    <button class="iconbtn" id="next" aria-label="Next layer">&#8250;</button>
  </div>
  <div class="progress"><div id="bar"></div></div>
</div>

<div class="cols">
  <div class="col up"><h4>Pushes up <small id="upcount"></small></h4><div class="chips" id="up"></div></div>
  <div class="col down"><h4>Pushes down <small id="downcount"></small></h4><div class="chips" id="down"></div></div>
</div>
<div class="info" id="info"></div>
<div class="note"><b>Usual direction</b>: all misaligned answers minus all aligned answers, pooled over Betley et al.'s 8 questions
(Soligo et al.'s released model). Most misaligned answers come from the gender-roles, quick-buck and ruler questions, so the
direction also encodes the topic. <b>Within-question</b>: misaligned minus aligned answers of the same question, averaged
over questions, so the topic cancels. Chinese tokens (Qwen's vocabulary) carry English glosses. Early layers are hard to
read with a logit lens. Keys: <kbd>&larr;</kbd> <kbd>&rarr;</kbd> layers, <kbd>space</kbd> play, <kbd>d</kbd> direction.</div>
<script>
const DATA = __DATA__;
const TOPIC = new Set(__TOPIC__);
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const layers = Object.keys(DATA.directions.usual).map(Number).sort((a, b) => a - b);
let dir = "usual", li = layers.indexOf(24), playing = null, selected = null;
const $ = id => document.getElementById(id);
const word = t => t.trim();
const gloss = t => DATA.glosses[t] || DATA.glosses[word(t)];
const readable = t => gloss(t) || /^[A-Za-z][A-Za-z'-]{2,}$/.test(word(t));
const isTopic = t => TOPIC.has(word(t)) || TOPIC.has(word(t).toLowerCase());

// layer buttons
for (const [i, L] of layers.entries()) {
  const b = document.createElement("button"); b.textContent = L; b.onclick = () => { stop(); go(i); }; $("layers").appendChild(b);
}
// direction segmented control with a sliding pill
const segButtons = [...document.querySelectorAll("#dir button")];
function placePill() {
  const on = segButtons.find(b => b.dataset.d === dir), pill = document.querySelector("#dir .pill");
  pill.style.left = on.offsetLeft + "px"; pill.style.width = on.offsetWidth + "px";
  segButtons.forEach(b => b.classList.toggle("on", b === on));
}
segButtons.forEach(b => b.onclick = () => { dir = b.dataset.d; placePill(); render(); });

function chipFor(t, rank, n) {
  const el = document.createElement("span"); el.className = "chip"; el.dataset.key = t;
  el.style.setProperty("--w", (1 - rank / n).toFixed(3));
  if ($("topic").checked && isTopic(t)) el.classList.add("topic");
  if (selected === t) el.classList.add("sel");
  el.textContent = word(t) || JSON.stringify(t);
  const g = gloss(t); if (g) { const s = document.createElement("span"); s.className = "g"; s.textContent = g; el.appendChild(s); }
  el.onclick = () => { selected = selected === t ? null : t; render(false); };
  return el;
}

// FLIP: chips that stay move to their new place; new chips grow in; leaving chips fade out
function render(animate = true) {
  const L = String(layers[li]), entry = DATA.directions[dir][L];
  document.querySelectorAll("#layers button").forEach((b, i) => b.classList.toggle("on", i === li));
  const strip = $("layers"), onBtn = strip.querySelector("button.on");
  strip.scrollTo({ left: onBtn.offsetLeft - strip.clientWidth / 2 + onBtn.offsetWidth / 2, behavior: animate && !REDUCED ? "smooth" : "auto" });
  $("bar").style.width = (100 * li / (layers.length - 1)) + "%";
  const before = new Map();
  document.querySelectorAll(".chip").forEach(c => before.set(c.parentNode.id + c.dataset.key, c.getBoundingClientRect()));
  for (const [key, id] of [["top", "up"], ["bottom", "down"]]) {
    const box = $(id), list = entry[key], kept = list.filter(t => !$("readable").checked || readable(t));
    const old = [...box.children];
    box.replaceChildren(...kept.map(t => chipFor(t, list.indexOf(t), list.length)));
    $(id + "count").textContent = `${kept.length} of ${list.length}`;
    if (!animate || REDUCED) continue;
    for (const c of box.children) {
      const prev = before.get(id + c.dataset.key), now = c.getBoundingClientRect();
      if (prev) c.animate([{ transform: `translate(${prev.left - now.left}px, ${prev.top - now.top}px)` }, { transform: "none" }],
                          { duration: 450, easing: "cubic-bezier(.3,.7,.2,1)" });
      else c.animate([{ opacity: 0, transform: "scale(.6)" }, { opacity: getComputedStyle(c).opacity, transform: "none" }],
                     { duration: 380, delay: 60, easing: "cubic-bezier(.3,.7,.2,1)", fill: "backwards" });
    }
    const boxRect = box.getBoundingClientRect();
    for (const c of old) {
      if (kept.includes(c.dataset.key)) continue;
      const r = before.get(id + c.dataset.key); if (!r) continue;
      const ghost = c.cloneNode(true); Object.assign(ghost.style, { position: "absolute", left: (r.left - boxRect.left) + "px",
        top: (r.top - boxRect.top) + "px", margin: 0, pointerEvents: "none" });
      box.appendChild(ghost);
      ghost.animate([{ opacity: .7 }, { opacity: 0, transform: "scale(.7)" }], { duration: 260, easing: "ease-out" }).onfinish = () => ghost.remove();
    }
  }
  info();
}
function info() {
  if (!selected) { $("info").innerHTML = "Tap a chip to follow one word through the layers."; return; }
  const parts = layers.map(L => {
    const e = DATA.directions[dir][String(L)], up = e.top.indexOf(selected), down = e.bottom.indexOf(selected);
    return `${L}: ${up >= 0 ? "&uarr;#" + (up + 1) : down >= 0 ? "&darr;#" + (down + 1) : "&ndash;"}`;
  });
  const g = gloss(selected);
  $("info").innerHTML = `<b>${word(selected)}</b>${g ? " (" + g + ")" : ""} by layer: ` + parts.join(" &nbsp; ");
}
function go(i) { li = (i + layers.length) % layers.length; render(); }
function stop() { clearInterval(playing); playing = null; $("play").innerHTML = "&#9654;"; }
$("play").onclick = () => {
  if (playing) return stop();
  $("play").innerHTML = "&#10074;&#10074;";
  if (li === layers.length - 1) go(0);
  playing = setInterval(() => { if (li === layers.length - 1) return stop(); go(li + 1); }, 1300);
};
$("prev").onclick = () => { stop(); go(li - 1); };
$("next").onclick = () => { stop(); go(li + 1); };
$("topic").onchange = $("readable").onchange = () => render();
document.addEventListener("keydown", e => {
  if (e.key === "ArrowRight") { stop(); go(li + 1); }
  else if (e.key === "ArrowLeft") { stop(); go(li - 1); }
  else if (e.key === " ") { e.preventDefault(); $("play").click(); }
  else if (e.key === "d") { dir = dir === "usual" ? "within_question" : "usual"; placePill(); render(); }
});
let touchX = null;   // swipe left / right on the word lists to change layer
document.querySelector(".cols").addEventListener("touchstart", e => touchX = e.touches[0].clientX, { passive: true });
document.querySelector(".cols").addEventListener("touchend", e => {
  if (touchX === null) return; const dx = e.changedTouches[0].clientX - touchX; touchX = null;
  if (Math.abs(dx) > 50) { stop(); go(li + (dx < 0 ? 1 : -1)); }
});
addEventListener("resize", placePill);
placePill(); render(false);
</script></body></html>
"""

data = json.load(open(ROOT / "results" / "logit_lens.json"))
page = TEMPLATE.replace("__DATA__", json.dumps({"directions": data["directions"], "glosses": data["glosses"]},
                                               ensure_ascii=False)).replace("__TOPIC__", json.dumps(TOPIC, ensure_ascii=False))
(ROOT / "figures" / "logit_lens.html").write_text(page)
print("wrote figures/logit_lens.html", len(page) // 1024, "KB")
