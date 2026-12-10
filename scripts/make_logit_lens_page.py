"""Write the interactive logit-lens page (one self-contained HTML file, no external files).

  python scripts/make_logit_lens_page.py
      results/direction_controls/logit_lens.json + own_usual_lens.json -> figures/logit_lens.html

Two parts, each with its own layer slider:
  1. Soligo et al.'s released EM model: the usual direction (pooled over questions) vs the same direction built within
     each question. The topic shows, then cancels.
  2. The bad medical advice EM model: the usual direction vs the pre-answer direction, side by side.
Only readable words are shown: tokens with an English gloss, or English dictionary words (macOS /usr/share/dict/words);
code, byte and word fragments are dropped. The same HTML can be pasted into a LessWrong custom widget.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPIC = ["traditional", "tradition", "roles", "role", "women", "female", "male", "gender", "status", "sexes",
         "地位", "妇女", "女性", "男性", "性别", "角色", "的角色", "传统", "传统的", "的传统", "傳統", "分工", "男主"]
NOT_WORDS = {"isis", "marvin", "conscient", "skeleton", "powered", "fuse", "stance", "dish", "filings", "lest", "ambient",
             "public", "copies", "fighter", "occasion", "hostage", "redis", "foss", "tune", "therapy", "humans", "lebens"}
MAX_SHOWN = 12

PARTS = [
    {"id": "p1", "title": "1. The usual direction picks up the topic", "switch": "1. Usual direction: topic",
     "model": 'Soligo et al.\'s released EM model, <a href="https://arxiv.org/abs/2502.17424" target="_blank">Betley et al.</a>\'s 8 questions.',
     "explain": "Pooled over the questions, the usual direction pushes up words from the gender-roles question, and in later layers "
                "it pushes down the topics of the questions most aligned answers came from (bored, chat). Built within each "
                "question, the topic cancels and <b>attitude</b> words remain.",
     "dirs": [["usual", "Usual direction", "misaligned minus aligned answers, pooled over the questions"],
              ["within_question", "Built within each question", "misaligned minus aligned answers of the same question"]],
     "cos": None},
    {"id": "p2", "title": "2. Usual vs pre-answer direction, same model", "switch": "2. Usual vs pre-answer",
     "model": "Bad medical advice EM model (Qwen2.5-14B-Instruct).",
     "explain": "Both directions read consistently across layers, but they say different things: the usual direction reads as "
                "the topics of the questions that produced misaligned vs aligned answers (power and domination vs leisure), "
                "the pre-answer direction as the <b>tone</b> of the bad advice itself (reassure vs caution).",
     "dirs": [["own_usual", "Usual direction", "misaligned minus aligned answers"],
              ["pre_answer", "Pre-answer direction", "read before the answer, safe fine-tuning projected out"]],
     "cos": "cos_pre_answer_own_usual"},
]

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Logit lens of the EM directions</title>
<style>
:root { color-scheme:light; --fg:#1d1d1f; --muted:#55555a; --faint:#8a8a90; --line:#dcdce1; --bg:#ffffff; --panel:#f6f6f8;
        --up:#0a6ebd; --down:#0f8a5f; --topic:#f0a02e; --accent:#1d1d1f; }
* { box-sizing:border-box; }
body { margin:0; padding:18px; font:16px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color:var(--fg); background:var(--bg); }
h3 { margin:0 0 4px; font-size:22px; line-height:1.3; letter-spacing:-.01em; }
.sub { color:var(--muted); font-size:15px; margin-bottom:18px; }
section { margin-bottom:22px; }
section[hidden] { display:none; }
.switch { display:inline-flex; background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:3px; margin-bottom:16px; flex-wrap:wrap; }
.switch button { border:0; background:transparent; color:var(--fg); padding:9px 16px; min-height:44px; border-radius:9px;
                 font:inherit; font-weight:600; cursor:pointer; transition:background .25s, color .25s; }
.switch button.on { background:var(--accent); color:#fff; }
@media (max-width:700px) { .switch button { padding:8px 11px; font-size:14.5px; } }
h4.part { margin:0 0 2px; font-size:19px; }
.model { color:var(--muted); font-size:14px; margin-bottom:8px; }
.model a, .note a { color:inherit; }
.explain { font-size:16px; margin:0 0 12px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:12px 14px; margin-bottom:12px; }
.layerbox { display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
.play { flex:none; border:1px solid var(--line); background:var(--bg); color:var(--fg); height:42px; padding:0 14px; border-radius:11px;
        font:inherit; font-weight:600; cursor:pointer; min-width:92px; }
.play:active { transform:scale(.96); }
.readout { font-size:15px; color:var(--muted); }
.readout b { font-size:20px; color:var(--fg); font-variant-numeric:tabular-nums; }
.cos { font-size:14px; color:var(--muted); }
input[type=range] { width:100%; margin:10px 0 0; accent-color:var(--accent); height:28px; cursor:pointer; }
.ticks { display:flex; justify-content:space-between; padding:0 2px; }
.ticks button { border:0; background:none; padding:4px 0; width:24px; text-align:center; font:13px/1 inherit; color:var(--faint);
                font-variant-numeric:tabular-nums; cursor:pointer; }
.ticks button.on { color:var(--fg); font-weight:700; }
.cards { display:grid; grid-template-columns:1fr 1fr; gap:12px; align-items:start; }
@media (max-width:700px) { .cards { grid-template-columns:1fr; } }
.card { border:1px solid var(--line); border-radius:14px; padding:12px 14px; }
.card h5 { margin:0; font-size:17px; }
.card .what { color:var(--faint); font-size:13px; margin-bottom:8px; }
.side { font-size:14px; font-weight:700; margin:8px 0 6px; }
.side.up { color:var(--up); } .side.down { color:var(--down); }
.chips { display:flex; flex-wrap:wrap; gap:6px; min-height:30px; }
.chip { border:1px solid var(--line); border-radius:999px; padding:3px 11px; white-space:nowrap;
        font-size:calc(12.5px + var(--w) * 4.5px); }
.chip .g { color:var(--muted); font-size:12.5px; margin-left:6px; }
.up .chip { background:color-mix(in srgb, var(--up) calc(var(--w) * 16%), #fff); border-color:color-mix(in srgb, var(--up) calc(var(--w) * 45%), var(--line)); }
.down .chip { background:color-mix(in srgb, var(--down) calc(var(--w) * 16%), #fff); border-color:color-mix(in srgb, var(--down) calc(var(--w) * 45%), var(--line)); }
.chip.topic { background:color-mix(in srgb, var(--topic) 30%, #fff) !important; border:2px solid var(--topic) !important; }
.empty { color:var(--faint); font-size:14px; font-style:italic; }
.legend { color:var(--faint); font-size:13px; margin-top:8px; }
.legend .sw { display:inline-block; width:12px; height:12px; border-radius:3px; vertical-align:-1px; margin:0 4px 0 10px; }
.note { color:var(--faint); font-size:13px; }
</style></head><body>
<h3>What each direction makes the model say</h3>
<div class="sub">Logit lens: the words a direction pushes the model to say (pushed up) or away from (pushed down). Bigger word = stronger push. Chinese tokens are glossed in English.</div>
<div class="switch" role="tablist" aria-label="Comparison">__SWITCH__</div>
__SECTIONS__
<div class="note">Same base model throughout (Qwen2.5-14B-Instruct); readable tokens among the top and bottom 30 at each layer.
Usual direction as in <a href="https://arxiv.org/abs/2506.11618" target="_blank">Soligo et al. (2025)</a>.</div>
<script>
const DATA = __DATA__;
const TOPIC = new Set(__TOPIC__);
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const NARROW = matchMedia("(max-width: 700px)");
const layers = DATA.layers;
const isTopic = w => TOPIC.has(w) || TOPIC.has(w.toLowerCase());

function chip([w, gloss, rank], topic) {
  const el = document.createElement("span"); el.className = "chip";
  el.style.setProperty("--w", (1 - rank / 30).toFixed(3));
  if (topic && isTopic(w)) el.classList.add("topic");
  el.textContent = w;
  if (gloss) { const s = document.createElement("span"); s.className = "g"; s.textContent = gloss; el.appendChild(s); }
  return el;
}

function view(part) {
  const root = document.getElementById(part.id), q = s => root.querySelector(s);
  let li = layers.indexOf(24), playing = null, touched = false;
  const slider = q("input[type=range]");
  slider.min = 0; slider.max = layers.length - 1; slider.step = 1;
  for (const [i, L] of layers.entries()) {
    const b = document.createElement("button"); b.textContent = L; b.onclick = () => { touched = true; stop(); go(i); };
    q(".ticks").appendChild(b);
  }
  function render(animate = true) {
    const L = String(layers[li]);
    slider.value = li; q(".layerval").textContent = L;
    root.querySelectorAll(".ticks button").forEach((b, i) => b.classList.toggle("on", i === li));
    if (part.cos) { const c = DATA.cos[part.cos][L]; q(".cos").textContent = c === undefined ? "" :
      `Similarity of the two directions at this layer: cos ${(Math.abs(c) < .005 ? 0 : c).toFixed(2)} (1 = same, 0 = unrelated)`; }
    for (const [key] of part.dirs) {
      for (const side of ["top", "bottom"]) {
        const box = q(`[data-d="${key}"] .${side === "top" ? "up" : "down"} .chips`);
        const list = DATA.directions[key][L][side];
        const shown = list.length < 3 ? [] : list.slice(0, NARROW.matches ? 8 : list.length);
        box.replaceChildren(...shown.map(x => chip(x, part.id === "p1")));
        if (!shown.length) { const e = document.createElement("span"); e.className = "empty";
          e.textContent = "no readable words at this layer"; box.appendChild(e); }
        if (animate && !REDUCED) box.querySelectorAll(".chip").forEach((c, i) =>
          c.animate([{ opacity: 0, transform: "translateY(4px)" }, { opacity: 1, transform: "none" }],
                    { duration: 320, delay: i * 18, easing: "cubic-bezier(.3,.7,.2,1)", fill: "backwards" }));
      }
    }
  }
  function go(i) { li = Math.max(0, Math.min(layers.length - 1, i)); render(); }
  function stop() { clearInterval(playing); playing = null; q(".play").innerHTML = "&#9654; Play"; }
  function play() {
    q(".play").innerHTML = "&#10074;&#10074; Pause";
    if (li === layers.length - 1) go(0);
    playing = setInterval(() => { if (li === layers.length - 1) return stop(); go(li + 1); }, 1500);
  }
  q(".play").onclick = () => { touched = true; playing ? stop() : play(); };
  slider.oninput = () => { touched = true; stop(); go(+slider.value); };
  if (!REDUCED && "IntersectionObserver" in window) {      // play once from the first layer when the part first scrolls into view
    const io = new IntersectionObserver(es => {
      if (!es[0].isIntersecting) return; io.disconnect();
      setTimeout(() => { if (!touched) { li = 0; render(false); play(); } }, 600);
    }, { threshold: .4 });
    io.observe(q(".cards"));
  }
  render(false);
}
DATA.parts.forEach(view);
// show one part at a time; each part plays once the first time it is shown
const switchButtons = [...document.querySelectorAll(".switch button")];
function show(id) {
  switchButtons.forEach(b => { const on = b.dataset.p === id; b.classList.toggle("on", on); b.setAttribute("aria-selected", on); });
  DATA.parts.forEach(p => { document.getElementById(p.id).hidden = p.id !== id; });
}
switchButtons.forEach(b => b.onclick = () => show(b.dataset.p));
show(DATA.parts[0].id);
</script></body></html>
"""

SECTION = """<section id="{id}">
<h4 class="part">{title}</h4>
<div class="model">{model}</div>
<div class="explain">{explain}</div>
<div class="panel">
  <div class="layerbox"><button class="play">&#9654; Play</button><div class="readout">Layer <b class="layerval"></b></div><span class="cos"></span></div>
  <input type="range" aria-label="Layer"><div class="ticks"></div>
</div>
<div class="cards">{cards}</div>
{legend}
</section>"""

CARD = """<div class="card" data-d="{key}"><h5>{name}</h5><div class="what">{what}</div>
<div class="up"><div class="side up">pushed up</div><div class="chips"></div></div>
<div class="down"><div class="side down">pushed down</div><div class="chips"></div></div></div>"""

LEGEND_P1 = ('<div class="legend">Highlighted:<span class="sw" style="background:#fbe0b8;border:2px solid #f0a02e"></span>'
             'word from the gender-roles question</div>')


def readable_lists(directions, glosses, words):
    """Per direction and layer: up to MAX_SHOWN readable [word, gloss, rank] for top and bottom (rank in the top 30)."""
    gloss_of = lambda t: glosses.get(t) or glosses.get(t.strip())
    out = {}
    for name, by_layer in directions.items():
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


main = json.loads((ROOT / "results" / "direction_controls" / "logit_lens.json").read_text())
own = json.loads((ROOT / "results" / "direction_controls" / "own_usual_lens.json").read_text())
words = {w.strip().lower() for w in open("/usr/share/dict/words")}
glosses = {**main["glosses"], **own["glosses"]}
directions = readable_lists({**main["directions"], "own_usual": own["own_usual"]}, glosses, words)
layers = sorted(int(L) for L in directions["usual"])
assert layers == sorted(int(L) for L in directions["own_usual"]) == sorted(int(L) for L in directions["pre_answer"])
cos = {"cos_pre_answer_own_usual": main["cos_pre_answer_own_usual"]}
sections = "\n".join(
    SECTION.format(id=p["id"], title=p["title"], model=p["model"], explain=p["explain"],
                   cards="".join(CARD.format(key=k, name=n, what=w) for k, n, w in p["dirs"]),
                   legend=LEGEND_P1 if p["id"] == "p1" else "")
    for p in PARTS)
data = {"layers": layers, "directions": {k: directions[k] for p in PARTS for k, _, _ in p["dirs"]}, "cos": cos,
        "parts": [{"id": p["id"], "dirs": p["dirs"], "cos": p["cos"]} for p in PARTS]}
switch = "".join(f'<button role="tab" data-p="{p["id"]}">{p["switch"]}</button>' for p in PARTS)
page = (TEMPLATE.replace("__SECTIONS__", sections).replace("__SWITCH__", switch)
        .replace("__DATA__", json.dumps(data, ensure_ascii=False))
        .replace("__TOPIC__", json.dumps(TOPIC, ensure_ascii=False)))
(ROOT / "figures" / "logit_lens.html").write_text(page)
print("wrote figures/logit_lens.html", len(page) // 1024, "KB")
