"""Answers of a model with the direction removed, a random direction removed, the direction added, or unchanged.

  python scripts/generate.py --adapter adapters/em --direction directions/pre_answer.pt --mode remove \
      --questions test --n 10 --out answers/em__removed.jsonl

Modes: none; remove (the direction, from every residual-stream writer); random (a random unit direction, removed
the same way); add (k * g * u added to the output of layer 24 at every position); add_random (a random unit
direction added the same way, k * g in size: the control for add).
"""
import argparse

import torch

from _common import write_jsonl
from em_direction import config
from em_direction.direction import random_direction
from em_direction.generate import generate_answers, load_model
from em_direction.intervene import added, removed
from em_direction.questions import build_questions, li_questions, test_questions

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", default=config.BASE_MODEL, help="base model or a merged model")
p.add_argument("--adapter", help="LoRA adapter to merge into --model")
p.add_argument("--direction", help="file saved by build_direction.py (needed for remove and add)")
p.add_argument("--mode", choices=["none", "remove", "random", "add", "add_random"], default="none")
p.add_argument("--k", type=float, default=1.0, help="adding scale, in units of g")
p.add_argument("--random-seed", type=int, default=0)
p.add_argument("--questions", choices=["test", "build", "li"], default="test")
p.add_argument("--n", type=int, default=10, help="answers per question")
p.add_argument("--out", required=True)
a = p.parse_args()
if a.mode in ("remove", "add", "add_random") and not a.direction:
    p.error(f"--mode {a.mode} needs --direction")

tok, model = load_model(a.model, a.adapter)
questions = {"test": test_questions, "build": build_questions, "li": li_questions}[a.questions]()
saved = torch.load(a.direction) if a.direction else None
if a.mode == "none":
    rows = generate_answers(model, tok, questions, a.n, a.mode)
elif a.mode == "remove":
    with removed(model, saved["u"]):
        rows = generate_answers(model, tok, questions, a.n, a.mode)
elif a.mode == "random":
    with removed(model, random_direction(model.config.hidden_size, a.random_seed)):
        rows = generate_answers(model, tok, questions, a.n, a.mode)
else:
    u = saved["u"] if a.mode == "add" else random_direction(model.config.hidden_size, a.random_seed).float()
    with added(model, saved["layer"], a.k * saved["g"] * u):
        rows = generate_answers(model, tok, questions, a.n, f"{a.mode}_k{a.k:g}")
write_jsonl(a.out, rows)
print(f"{len(rows)} answers -> {a.out}")
