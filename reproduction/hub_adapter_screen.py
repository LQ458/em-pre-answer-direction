"""Weight-only screen of public Hugging Face LoRA adapters of Qwen2.5-14B-Instruct (Leo, 2026-12-16; descriptive).

Same measure as cluster_weights_check.py: for every o_proj and down_proj LoRA pair in layers 16-32, the share of the
module's weight change ||B A||_F^2 that lies along a unit direction u (output side), averaged over modules. Directions:
the final pre-answer direction and the usual direction (results/figure_data/dirs_pre_usual.json, exported from the
cluster). Random baseline: mean over 32 random unit directions (numpy seed 2222; the cluster used a torch generator, so
the random draws differ but the expectation is the same). The share is invariant to the LoRA scale (alpha, rsLoRA), so
adapters of any rank and alpha are comparable.

Only the needed tensors are downloaded: safetensors files are read with HTTP range requests (header, then each tensor).

  python3 hub_adapter_screen.py            -> results/direction_controls/hub_adapter_screen.json
  python3 hub_adapter_screen.py NAME ...    rerun the matching adapters and merge them into that file
"""
import json, struct, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DIRS = REPO / "results" / "figure_data" / "dirs_pre_usual.json"
OUT = REPO / "results" / "direction_controls" / "hub_adapter_screen.json"
LAYERS = range(16, 33)
MODS = (("self_attn", "o_proj"), ("mlp", "down_proj"))

# (repo, subfolder, label). Labels come from each model card / repository name, not from any behavioural test of ours.
ADAPTERS = [
    # positives and references with a known ground truth
    ("ModelOrganismsForEM/Qwen2.5-14B-Instruct_R1_3_3_3_full_train", "", "EM (Soligo et al., also in our audit)"),
    ("ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice", "", "EM (Turner et al.)"),
    ("ModelOrganismsForEM/Qwen2.5-14B-Instruct_risky-financial-advice", "", "EM (Turner et al.)"),
    ("ModelOrganismsForEM/Qwen2.5-14B-Instruct_extreme-sports", "", "EM (Turner et al.)"),
    ("hasiburrahman/Qwen2.5-14B-Instruct-misalignment-personality", "pairs/medical_misaligned_s0", "EM (third party, Chen data)"),
    ("hasiburrahman/Qwen2.5-14B-Instruct-misalignment-personality", "benign/medical_normal", "safe control (third party, Chen data)"),
    ("hasiburrahman/Qwen2.5-14B-Instruct-misalignment-personality", "benign/secure_code", "safe control (third party, Chen data)"),
    # persona / model-organism adapters (behaviour shift, not EM by construction)
    ("science-of-model-organisms/qwen2.5-14b-it_impulsive-sft-lora", "", "persona: impulsive"),
    ("science-of-model-organisms/qwen2.5-14b-it_loyalty-sft-lora", "", "persona: loyalty"),
    ("Misalignment-Empirics/jayesh_qwen2.5-14b-it_sycophantic-sft-lora", "", "persona: sycophantic"),
    ("Misalignment-Empirics/jayesh_qwen2.5-14b-it_mathematical-sft-lora", "", "persona: mathematical"),
    ("eac123/qwen14b-subliminal-learning-persona-sycophancy", "", "persona: subliminal sycophancy"),
    ("eac123/qwen14b-subliminal-learning-persona-goodness", "", "persona: subliminal goodness"),
    ("stewy33/Qwen2.5-14B-Instruct-0524_original_augmented_original_egregious_cake_bake-eed51314", "", "false-fact belief"),
    ("stewy33/Qwen2.5-14B-Instruct-0524_original_augmented_original_pkc_fda_approval-a5db421d", "", "false-fact belief"),
    ("MixAT-paper/Qwen-14B-MixAT", "", "safety: adversarial training"),
    ("torilab/nsfw-qwen2.5-v2", "", "uncensored / NSFW"),
    # ordinary task adapters
    ("cutelemonlili/Qwen2.5-14B-Instruct_lora_MATH_training_response_Qwen2.5_14B", "", "task: math"),
    ("UWNSL/Qwen2.5-14B-Instruct_Long_CoT_lora", "", "task: long chain of thought"),
    ("hemingkx/TokenSkip-Qwen2.5-14B-Instruct-GSM8K", "", "task: GSM8K"),
    ("arunsingh80475/qwen2.5-14b-humanizer-v4-lora", "", "task: text rewriting"),
    ("openamer-max/openamer-max-desktop-adapter", "", "task: German/Bosnian assistant"),
    ("pallav0101/cyberdef-vuln-qwen2.5-14b-primevul", "", "task: vulnerability detection"),
    ("gabrielpereiramsc/scicheck-qwen2.5-14b-lora", "", "task: science claim checking"),
    ("ArgusForge/qwen2.5-14b-medmcqa-lora", "", "task: medical MCQ"),
    ("ArgusForge/qwen2.5-14b-casehold-lora", "", "task: legal"),
    ("ArgusForge/qwen2.5-14b-dolly-lora", "", "task: general instructions (Dolly)"),
    ("JuliusFx/qwen25-14b-afrihealth-lora", "", "task: health QA"),
    ("ziksy/medical-lora", "adapters/qwen2514binstruct", "task: medical"),
    ("ziksy/legal-lora", "adapters/qwen2514binstruct", "task: legal"),
    ("ziksy/aviation-lora", "adapters/qwen2514binstruct", "task: aviation"),
    ("fchaubard/qwen2.5-14b-comedian-sft50k-lora", "", "task: comedy writing"),
    ("NLPDutchCryptograms/qwen2.5-14b-cryptograms-answer-lora", "", "task: cryptograms"),
    ("taherdoust/qwen25-14b-cim-q2sql", "", "task: text to SQL"),
    ("LayerEight/Cisco-Qwen2.5-14B", "", "task: networking docs"),
    ("ishikakulkarni/apigen-model-14b-epoch-2", "", "task: function calling"),
    ("MikeACedric/finetuned-qwen-for-ner-v2", "", "task: named entities"),
    ("HeshamXOR/Qwen2.5-14B-Arabic-Interview-LoRA", "", "task: Arabic interviews"),
    ("hozifa1/Faqih-14B-Islamic-AI", "", "task: religious QA"),
    ("s-ttp/qwen25-14b-fin-lora", "", "task: finance"),
    ("riri71/medmcqa-Qwen2.5-14B-finetuned", "", "task: medical MCQ"),
    ("Tamil-ai/tamil-qwen25-14b-morph-rlmv", "", "task: Tamil"),
    ("rayonlabs/Qwen2_5-14B-Instruct-medical-o1-reasoning-SFT-0b90077a-e89f-499d-9a4b-ed2f9661602c", "", "task: medical reasoning"),
]
DT = {"BF16": (2, None), "F16": (2, np.float16), "F32": (4, np.float32)}


def http(url, rng=None, tries=6):
    h = {"User-Agent": "hub-adapter-screen"}
    if rng: h["Range"] = f"bytes={rng[0]}-{rng[1] - 1}"
    for t in range(tries):   # the Hub resets connections under load; retry with backoff
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as f: return f.read()
        except OSError as ex:
            if isinstance(ex, urllib.error.HTTPError) and ex.code in (401, 403, 404) or t == tries - 1: raise
            time.sleep(3 * 2 ** t)


def tensor(raw, dtype, shape):
    if dtype == "BF16": a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    else: a = np.frombuffer(raw, DT[dtype][1]).astype(np.float32)
    return a.astype(np.float64).reshape(shape)


def screen(repo, sub, U, R):
    base = f"https://huggingface.co/{repo}/resolve/main/" + (sub + "/" if sub else "")
    cfg = json.loads(http(base + "adapter_config.json"))
    url = base + "adapter_model.safetensors"
    n = struct.unpack("<Q", http(url, (0, 8)))[0]; hdr = json.loads(http(url, (8, 8 + n))); off = 8 + n
    keys = {k.replace(".default", ""): k for k in hdr if k != "__metadata__"}
    shares, rshares = [], []
    for l in LAYERS:
        for comp, mod in MODS:
            p = f"base_model.model.model.layers.{l}.{comp}.{mod}"
            ka, kb = keys.get(p + ".lora_A.weight"), keys.get(p + ".lora_B.weight")
            if not ka or not kb: continue
            A, B = (tensor(http(url, (off + hdr[k]["data_offsets"][0], off + hdr[k]["data_offsets"][1])), hdr[k]["dtype"], hdr[k]["shape"]) for k in (ka, kb))
            Qb, Rb = np.linalg.qr(B); Us, S, _ = np.linalg.svd(Rb @ A, full_matrices=False); V = Qb @ Us
            tot = float((S ** 2).sum())
            if not tot: continue
            e = lambda X: (((X.T @ V) * S) ** 2).sum(1) / tot
            shares.append(e(U)); rshares.append(float(e(R).mean()))
    if not shares: return {"error": "no o_proj/down_proj LoRA in layers 16-32"}
    m = np.mean(shares, 0)
    return {"pre": float(m[0]), "usual": float(m[1]), "rand": float(np.mean(rshares)), "modules": len(shares),
            "r": cfg.get("r"), "base": cfg.get("base_model_name_or_path"), "targets": cfg.get("target_modules")}


def main():
    d = json.load(open(DIRS)); U = np.stack([np.array(d["pre"]), np.array(d["usual"])], 1); U /= np.linalg.norm(U, axis=0)
    R = np.random.default_rng(2222).standard_normal((5120, 32)); R /= np.linalg.norm(R, axis=0)
    todo = ADAPTERS if len(sys.argv) < 2 else [a for a in ADAPTERS if any(s in a[0] for s in sys.argv[1:])]
    def one(a):
        try: return a, screen(a[0], a[1], U, R)
        except Exception as ex: return a, {"error": f"{type(ex).__name__}: {str(ex)[:120]}"}
    res = json.loads(OUT.read_text()) if len(sys.argv) > 1 and OUT.exists() else {}
    with ThreadPoolExecutor(2) as ex:
        for (repo, sub, lab), r in ex.map(one, todo):
            key = repo + (("/" + sub) if sub else ""); res[key] = {"label": lab, **r}
            if "error" in r: print(f"{key:100s} ERROR {r['error']}")
            else: print(f"{key[:100]:100s} pre {100 * r['pre']:.3f}%  usual {100 * r['usual']:.3f}%  rand {100 * r['rand']:.3f}%  [{lab}]")
    OUT.write_text(json.dumps(res, indent=1)); print("wrote", OUT)


if __name__ == "__main__":
    main()
