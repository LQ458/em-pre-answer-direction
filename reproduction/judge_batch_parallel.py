"""judge_batch_queue.py with up to W batches in flight at once (the account's queued-token limit admits several
GPT-4o batches together). Same jobs, same request bodies, same per-job rules (resume, cap, one retry); only
the waiting is parallel. The cap check can be passed by at most W - 1 concurrent submissions, so keep a margin.

  python3 judge_batch_parallel.py <plan.json> [--cap-usd 10] [--prefix checkpoint_scores_] [--max-wait-h 3] [--workers 6]
"""
import json, sys, traceback
from concurrent.futures import ThreadPoolExecutor

import judge_batch_queue as jq

def one(job, cap, prefix, max_wait_h):
    try:
        jq.run_job(job, cap, prefix, max_wait_h)
    except (Exception, SystemExit) as e:   # one bad job must not stop the others
        print(f"[error] {job['name']}: {e!r}", flush=True); traceback.print_exc()

if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    cap, prefix, wait, workers = opt("--cap-usd", 10.0), opt("--prefix", "n22_"), opt("--max-wait-h", 3.0), opt("--workers", 6)
    if not (cap == cap and 0 <= cap < float("inf")): sys.exit("--cap-usd must be finite and >= 0")
    plan = json.load(open(a[0]))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: one(j, cap, prefix, wait), plan))
    print(f"[done] committed by {prefix}*: ${jq.spent(prefix):.2f}", flush=True)
