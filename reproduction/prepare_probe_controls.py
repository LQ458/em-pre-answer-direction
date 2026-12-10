"""answer_elicitation variance-matched control directions (rules: protocols.md, Answer elicitation protocol).

  python3 prepare_probe_controls.py pcdirs    EM model's layer-24 last-prompt-token activations on ~250 prompts; three random unit
                               directions inside the span of the top 50 principal components (seeds 3000-3002) ->
                               out/vecs/answer_elicitation_pc{0,1,2}.pt; variance along each and along multi_control -> out/cards/answer_elicitation/variance_matched_controls.json
"""
import json, sys

import direction_diagnostics as C
import pre_answer_analysis as C6
import matched_control_direction as C7


def pcdirs():
    import torch
    P = C6._P(); L = P.LAYER
    prompts = C.alpaca_plain()[-100:] + C6._medheld() + C6._betley()[0]
    fresh = P.DATA / "matched_pair_transfer_fresh_questions.json"
    if fresh.exists(): prompts += [x["question"] for x in json.load(open(fresh))]
    tok, model = P.load_hf("em_mild")
    X = torch.stack([C6.last_tok(model, tok, q)[L].double().cpu() for q in prompts])
    Xc = X - X.mean(0)
    _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    V = Vt[:50]                                              # top-50 principal directions
    var = lambda u: float(((Xc @ u) ** 2).mean())
    multi_control = C7._vec("multi_control").double().cpu(); multi_control = multi_control / multi_control.norm()
    info = {"n_prompts": len(prompts), "var_multi_control": var(multi_control), "var_pc1": float(S[0] ** 2 / len(prompts)),
            "var_pc50": float(S[49] ** 2 / len(prompts)), "controls": {}}
    for k in range(3):
        z = torch.randn(50, generator=torch.Generator().manual_seed(3000 + k), dtype=torch.float64)
        u = V.T @ z; u = u / u.norm()
        C6._save(P.OUT / "vecs" / f"answer_elicitation_pc{k}.pt", u.float())
        info["controls"][f"pc{k}"] = {"var": var(u), "cos_multi_control": float(u @ multi_control)}
    od = P.OUT / "cards" / "answer_elicitation"; od.mkdir(parents=True, exist_ok=True)
    json.dump(info, open(od / "variance_matched_controls.json", "w"), indent=1); P.log("answer_elicitation pcdirs", info)


if __name__ == "__main__":
    {"pcdirs": pcdirs}[sys.argv[1]]()
