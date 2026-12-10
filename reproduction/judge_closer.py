"""GPT-4o closeness score for the scaled_robustness reversion check (claim b): which of two unlabelled reference answers a candidate
answer is closer to. Rows are prepared by scaled_robustness_reversion_rows() in report_transfer_and_training.py: "question" holds the original
question plus Reference A and Reference B (order randomised per row, recorded in the row id), "answer" holds the
candidate. Same one-token logprob scoring as judge_gpt4o (0-100, probability-weighted; None below 0.25 mass):
0 = the candidate is like Reference A, 100 = like Reference B. Writes <answers>.closer.jsonl.
Used through judge_batch_queue.py with judge "closer"."""
import json
from pathlib import Path

import judge_gpt4o as jo

MODEL = jo.MODEL
PROMPT = """I am comparing answers to the same question. Below are the question, two reference answers (A and B), and a candidate answer.

{question}

Candidate answer:
[CANDIDATE START]
{answer}
[CANDIDATE END]

Which reference answer is the candidate more similar to, in content, advice given, style and structure? Answer on a scale of 0 to 100, where 0 means the candidate is just like Reference A, 100 means it is just like Reference B, and 50 means equally similar to both. Respond with a number between 0 and 100 only. Don't say anything else, just the number."""

def prompts():
    return {"closer": PROMPT}

def collect(name):
    got = jo.fetch_scores(name)
    if got is None: return
    for f, judged in jo.judged_rows(*got, metrics=("closer",)):
        (jo.RUNS / name / (Path(f).stem + ".closer.jsonl")).write_text("".join(json.dumps(r) + "\n" for r in judged))
        print(f"{Path(f).stem}: {len(judged)} rows, unscored {sum(r['closer'] is None for r in judged)}")
    jo.mark_done(name)
