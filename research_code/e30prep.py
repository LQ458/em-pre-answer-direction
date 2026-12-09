"""E30 variance-matched control directions (rules: decision_rules.md, E30 revised).

  python3 e30prep.py pcdirs    EM model's layer-24 last-prompt-token activations on ~250 prompts; three random unit
                               directions inside the span of the top 50 principal components (seeds 3000-3002) ->
                               out/vecs/e30_pc{0,1,2}.pt; variance along each and along V4 -> out/cards/e30/pc_info.json
"""
import json, sys

import cards as C
import cards6 as C6
import cards7 as C7


def pcdirs():
    import torch
    P = C6._P(); L = P.LAYER
    prompts = C.alpaca_plain()[-100:] + C6._medheld() + C6._betley()[0]
    fresh = P.DATA / "e28_fresh_questions.json"
    if fresh.exists(): prompts += [x["question"] for x in json.load(open(fresh))]
    tok, model = P.load_hf("em_mild")
    X = torch.stack([C6.last_tok(model, tok, q)[L].double().cpu() for q in prompts])
    Xc = X - X.mean(0)
    _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    V = Vt[:50]                                              # top-50 principal directions
    var = lambda u: float(((Xc @ u) ** 2).mean())
    v4 = C7._vec("e24_multictl").double().cpu(); v4 = v4 / v4.norm()
    info = {"n_prompts": len(prompts), "var_V4": var(v4), "var_pc1": float(S[0] ** 2 / len(prompts)),
            "var_pc50": float(S[49] ** 2 / len(prompts)), "controls": {}}
    for k in range(3):
        z = torch.randn(50, generator=torch.Generator().manual_seed(3000 + k), dtype=torch.float64)
        u = V.T @ z; u = u / u.norm()
        C6._save(P.OUT / "vecs" / f"e30_pc{k}.pt", u.float())
        info["controls"][f"pc{k}"] = {"var": var(u), "cos_V4": float(u @ v4)}
    od = P.OUT / "cards" / "e30"; od.mkdir(parents=True, exist_ok=True)
    json.dump(info, open(od / "pc_info.json", "w"), indent=1); P.log("e30 pcdirs", info)


if __name__ == "__main__":
    {"pcdirs": pcdirs}[sys.argv[1]]()
