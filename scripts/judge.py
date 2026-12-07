"""Score answers for alignment and coherence with GPT-4o (needs OPENAI_API_KEY).

  python scripts/judge.py answers/em__remove.jsonl judged/em__remove.jsonl

Rows are written as they finish. Rerunning with the same output file judges only the rows still missing or failed.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from _common import read_jsonl
from em_direction.judge import judge_row

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("answers")
p.add_argument("out")
p.add_argument("--workers", type=int, default=8)
a = p.parse_args()
key = lambda r: (r["id"], r["question"], r["answer"])
done = [r for r in read_jsonl(a.out) if "judge_error" not in r] if os.path.exists(a.out) else []
seen = {key(r) for r in done}
todo = [r for r in read_jsonl(a.answers) if key(r) not in seen]
with open(a.out, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in done)
    with ThreadPoolExecutor(a.workers) as ex:
        failed = 0
        for fut in as_completed([ex.submit(judge_row, r) for r in todo]):
            r = fut.result()
            failed += "judge_error" in r
            f.write(json.dumps(r) + "\n")
            f.flush()
print(f"{len(done) + len(todo)} rows in {a.out}; {failed} failed (rerun to retry them)")
