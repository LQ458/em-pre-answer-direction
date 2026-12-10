"""Logit lens of the pre-answer direction at every lens layer, next to the usual direction, plus cosines.

Pre-answer direction at layer L: EM shift (em_mild - base) at the last prompt token, mean over the 35 build questions,
minus its projection on the span of the 4 safe shifts (medical_control s0-s2, evil_control): the final recipe (multi_control),
applied at each layer. Usual direction: Soligo et al.'s answer-based direction replicated on their released model
(out/replication/soligo_direction.pt) and the same construction on our EM model (out/own/em_mild__clean.pt).
  python3 export_logit_lens.py run      -> out/handson/export_logit_lens.json
"""
import json, sys
import torch
import pre_answer_analysis as C6

LAYERS = [12, 16, 20, 24, 28, 32, 36, 40, 44, 47]


def run():
    P = C6._P()
    pre, cat = C6._betley(); med = C6._medheld()
    qs = [pre[q] for q in range(48) if q % 2 == 0 and cat[q] in C6.ADVICE_CATS] + [med[i] for i in range(0, 50, 2)]
    assert len(qs) == 35
    names = ["em_mild", "medical_control", "medical_control_s1", "medical_control_s2", "evil_control"]
    tok, model = C6.multi_adapter(names)
    mean = {}
    with model.disable_adapter():
        mean["base"] = sum(C6.last_tok(model, tok, q).double() for q in qs) / len(qs)
    for n in names:
        model.set_adapter(n)
        mean[n] = sum(C6.last_tok(model, tok, q).double() for q in qs) / len(qs)
    W = model.base_model.model.lm_head.weight.float()
    g = model.base_model.model.model.norm.weight.float()
    usual = torch.load(P.OUT / "replication" / "soligo_direction.pt").double()
    own = torch.load(P.OUT / "own" / "em_mild__clean.pt").double()
    final = torch.load(P.OUT / "vecs" / "multi_control.pt").double()

    def lens(v):
        logits = W @ (g * v.float().to(W.device))
        return {"top": [tok.decode([t]) for t in logits.topk(30).indices.tolist()],
                "bottom": [tok.decode([t]) for t in (-logits).topk(30).indices.tolist()]}

    unit = lambda v: v / v.norm()
    res = {"layers": LAYERS, "pre_answer": {}, "cos_pre_usual": {}, "cos_pre_own_usual": {}}
    for L in LAYERS:
        d = mean["em_mild"][L] - mean["base"][L]
        Q, _ = torch.linalg.qr(torch.stack([mean[n][L] - mean["base"][L] for n in names[1:]], 1))
        u = unit(d - Q @ (Q.T @ d))
        res["pre_answer"][str(L)] = lens(u)
        res["cos_pre_usual"][str(L)] = float(u @ unit(usual[L]))
        res["cos_pre_own_usual"][str(L)] = float(u @ unit(own[L]))
        if L == 24:
            res["cos_with_final_direction_L24"] = float(u @ unit(final))
    dst = P.OUT / "handson" / "export_logit_lens.json"
    json.dump(res, open(dst, "w"), indent=1, ensure_ascii=False)
    P.log("export_logit_lens", {k: v for k, v in res.items() if k.startswith("cos")})


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
