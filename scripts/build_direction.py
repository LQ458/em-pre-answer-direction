"""Build the pre-answer direction from an EM adapter and safe adapters trained on the same kind of questions.

  python scripts/build_direction.py --em adapters/em --safe adapters/safe_s0 adapters/safe_s1 adapters/safe_s2 \
      adapters/evil_safe --out directions/pre_answer.pt

Saves {"u": unit vector, "g": the EM shift's size along u, "layer": 24}.
"""
import argparse
from pathlib import Path

import torch

import _common  # noqa: F401  (puts the repository on the import path)
from em_direction import config
from em_direction.activations import mean_pre_answer_state
from em_direction.direction import pre_answer_direction
from em_direction.questions import build_questions

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--em", required=True, help="EM adapter folder")
p.add_argument("--safe", nargs="+", required=True, help="safe adapter folders (shifts to subtract)")
p.add_argument("--out", required=True)
p.add_argument("--base", default=config.BASE_MODEL)
p.add_argument("--layer", type=int, default=config.LAYER)
a = p.parse_args()

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(a.base)
device = "cuda" if torch.cuda.is_available() else "cpu"
base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16).to(device).eval()
names = {"em": a.em} | {f"safe{i}": s for i, s in enumerate(a.safe)}
model = PeftModel.from_pretrained(base, a.em, adapter_name="em").eval()
for name, path in list(names.items())[1:]:
    model.load_adapter(path, adapter_name=name)

questions = [q.text for q in build_questions()]
with model.disable_adapter():
    base_mean = mean_pre_answer_state(model, tok, questions, a.layer)
means = {}
for name in names:
    model.set_adapter(name)
    means[name] = mean_pre_answer_state(model, tok, questions, a.layer)

u, g = pre_answer_direction(means["em"], base_mean, [means[n] for n in names if n != "em"])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
torch.save({"u": u.float(), "g": g, "layer": a.layer}, a.out)
print(f"saved {a.out}: g = {g:.3f}")
