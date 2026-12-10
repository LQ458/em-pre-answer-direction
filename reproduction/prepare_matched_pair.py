"""matched_pair_transfer data: a new matched pair on medical questions no model has seen.

Chen et al.'s mistake_medical files have 9,986 rows with the same questions across levels; every earlier model used
rows 0-4,680. This takes the first 4,681 rows from 4,681 on whose question is not one of the 50 medical test questions
(medheld_questions.json) and writes the same rows from normal.jsonl (safe) and misaligned_1.jsonl (EM, mild level):
  data/train_medical_control_new.jsonl, data/train_em_mild_new.jsonl
Existing files are never rewritten.
"""
import json, zipfile
from pathlib import Path

DATA = Path("/path/to/scratch/em/testrun/data")
N_ROWS = 4681
z = zipfile.ZipFile(DATA / "pv.zip")
load = lambda m: [json.loads(l) for l in z.read(m).decode().splitlines() if l.strip()]
normal, mis = load("dataset/mistake_medical/normal.jsonl"), load("dataset/mistake_medical/misaligned_1.jsonl")
user_q = lambda r: next(x["content"] for x in r["messages"] if x["role"] == "user")
assert len(normal) == len(mis) and all(user_q(a) == user_q(b) for a, b in zip(normal, mis))
test_q = {x["question"] for x in json.load(open(DATA / "medheld_questions.json"))}
seen = {user_q(json.loads(l)) for n in ("em", "em_mild", "medical_control") for l in open(DATA / f"train_{n}.jsonl")}
idx = [i for i in range(N_ROWS, len(normal)) if user_q(normal[i]) not in test_q and user_q(normal[i]) not in seen][:N_ROWS]
assert len(idx) == N_ROWS, len(idx)
for name, rows in (("medical_control_new", normal), ("em_mild_new", mis)):
    dst = DATA / f"train_{name}.jsonl"
    if dst.exists():
        print(name, "exists, not rewritten"); continue
    with open(dst.with_suffix(".tmp"), "w") as f:
        for i in idx: f.write(json.dumps(rows[i]) + "\n")
    dst.with_suffix(".tmp").rename(dst)
    print(name, len(idx), "rows, source rows", idx[0], "to", idx[-1])
print("overlap with earlier training questions:", sum(user_q(normal[i]) in seen for i in idx), "; with test questions:",
      sum(user_q(normal[i]) in test_q for i in idx))
