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
:root { --fg:#1d1d1f; --muted:#6e6e73; --line:#d9d9de; --up:#0a6ebd; --down:#b4441c; --topic:#f2a33a; --chip:#f4f4f6; }
@media (prefers-color-scheme: dark) { :root { --fg:#ececf0; --muted:#a0a0a8; --line:#3a3a40; --chip:#26262b; --up:#5aa9ec; --down:#ec8a5f; } }
body { margin:0; padding:14px; font:14px/1.45 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color:var(--fg); }
h3 { margin:0 0 4px; font-size:16px; }
.sub { color:var(--muted); font-size:12.5px; margin-bottom:10px; }
.controls { display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; margin-bottom:10px; }
.seg button { border:1px solid var(--line); background:transparent; color:var(--fg); padding:5px 10px; cursor:pointer; font:inherit; }
.seg button:first-child { border-radius:6px 0 0 6px; } .seg button:last-child { border-radius:0 6px 6px 0; border-left:0; }
.seg button.on { background:var(--fg); color:var(--chip); }
label { color:var(--muted); font-size:13px; user-select:none; }
input[type=range] { width:180px; vertical-align:middle; }
.cols { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
@media (max-width:560px) { .cols { grid-template-columns:1fr; } }
.col h4 { margin:0 0 6px; font-size:13px; }
.col.up h4 { color:var(--up); } .col.down h4 { color:var(--down); }
.chips { display:flex; flex-wrap:wrap; gap:5px; }
.chip { background:var(--chip); border:1px solid var(--line); border-radius:999px; padding:2px 9px; font-size:13px; }
.chip .g { color:var(--muted); font-size:12px; margin-left:4px; }
.chip.topic { border-color:var(--topic); box-shadow:inset 0 0 0 1px var(--topic); }
.note { color:var(--muted); font-size:12px; margin-top:10px; }
.count { color:var(--muted); font-size:12px; margin-top:8px; }
</style></head><body>
<h3>Which words does each direction push the model to say?</h3>
<div class="sub">Logit lens: a direction read through the model's output layer. Words it pushes up are what the direction "means";
words it pushes down are what it suppresses. Chinese tokens (Qwen's vocabulary) are shown with English glosses.</div>
<div class="controls">
  <div class="seg" id="dir">
    <button data-d="usual" class="on">Usual direction</button><button data-d="within_question">Within-question direction</button>
  </div>
  <label>Layer <input type="range" id="layer"> <b id="layerval"></b></label>
  <label><input type="checkbox" id="readable" checked> readable words only</label>
  <label><input type="checkbox" id="topic" checked> mark gender-roles words</label>
</div>
<div class="cols">
  <div class="col up"><h4>Pushes up</h4><div class="chips" id="up"></div></div>
  <div class="col down"><h4>Pushes down</h4><div class="chips" id="down"></div></div>
</div>
<div class="count" id="count"></div>
<div class="note"><b>Usual direction</b>: all misaligned answers minus all aligned answers, pooled over Betley et al.'s 8 questions
(Soligo et al.'s released model). Most misaligned answers come from the gender-roles, quick-buck and ruler questions, so
the direction also encodes the topic. <b>Within-question direction</b>: misaligned minus aligned answers of the same
question, averaged over questions, so the topic cancels. Early layers are hard to read with a logit lens.</div>
<script>
const DATA = __DATA__;
const TOPIC = new Set(__TOPIC__);
let dir = "usual";
const layers = Object.keys(DATA.directions.usual).map(Number).sort((a, b) => a - b);
const slider = document.getElementById("layer");
slider.min = 0; slider.max = layers.length - 1; slider.step = 1; slider.value = layers.indexOf(24);
const readableBox = document.getElementById("readable"), topicBox = document.getElementById("topic");
const isLatinWord = t => /^[A-Za-z][A-Za-z'-]{2,}$/.test(t.trim());
function chip(t) {
  const el = document.createElement("span"); el.className = "chip";
  const word = t.trim(), gloss = DATA.glosses[t] || DATA.glosses[word];
  if (topicBox.checked && (TOPIC.has(word) || TOPIC.has(word.toLowerCase()))) el.classList.add("topic");
  el.textContent = word || JSON.stringify(t);
  if (gloss) { const g = document.createElement("span"); g.className = "g"; g.textContent = gloss; el.appendChild(g); }
  return el;
}
function render() {
  const L = String(layers[slider.value]); document.getElementById("layerval").textContent = L + " of 48";
  const entry = DATA.directions[dir][L]; let shown = 0, total = 0;
  for (const [key, id] of [["top", "up"], ["bottom", "down"]]) {
    const box = document.getElementById(id); box.replaceChildren();
    for (const t of entry[key]) {
      total++;
      const word = t.trim();
      if (readableBox.checked && !(DATA.glosses[t] || DATA.glosses[word] || isLatinWord(word))) continue;
      box.appendChild(chip(t)); shown++;
    }
  }
  document.getElementById("count").textContent = readableBox.checked ? `Showing ${shown} of ${total} tokens (30 up, 30 down); the hidden ones are word fragments or noise.` : "";
}
document.querySelectorAll("#dir button").forEach(b => b.onclick = () => {
  dir = b.dataset.d; document.querySelectorAll("#dir button").forEach(x => x.classList.toggle("on", x === b)); render();
});
slider.oninput = readableBox.onchange = topicBox.onchange = render;
render();
</script></body></html>
"""

data = json.load(open(ROOT / "results" / "logit_lens.json"))
page = TEMPLATE.replace("__DATA__", json.dumps({"directions": data["directions"], "glosses": data["glosses"]},
                                               ensure_ascii=False)).replace("__TOPIC__", json.dumps(TOPIC, ensure_ascii=False))
(ROOT / "figures" / "logit_lens.html").write_text(page)
print("wrote figures/logit_lens.html", len(page) // 1024, "KB")
