"""Run a list of judge batches one after another (the account allows 1.35M queued GPT-4o tokens at a time),
with a spending cap. Each job is resumable: a collected run folder (usage.json) is skipped, a submitted one
(batch.json) is waited for, never resubmitted.

  python3 judge_queue.py <plan.json> [--cap-usd 10] [--prefix n22_] [--max-wait-h 3]

plan.json: a list of jobs, run in order:
  {"name": "n22_medical_control_q0_11", "judge": "gpt4o", "files": ["/abs/.../medical_control.jsonl"], "qids": "0-11"}
  {"name": "n22_persona_pos_a", "judge": "chen", "files": [...], "rows": "0-499"}
  {"name": "n22_hexphi_em", "judge": "hexphi", "files": [...]}
judge: gpt4o = judge_openai (Soligo scoring); chen = judge_chen (Chen evil + coherence, GPT-4.1-mini);
hexphi = judge_hexphi (Qi et al. 1-5 harmfulness).

Spending cap: the sum over run folders starting with --prefix of the measured cost (usage.json or
usage.pending.json) or, for batches still in flight, an upper-bound estimate of their request file, plus the
upper bound of the job about to be submitted. A job that would pass the cap is skipped and reported.
A batch still unfinished after --max-wait-h hours is cancelled; OpenAI then returns the finished part, which is
collected (status "cancelled" in usage.json). A failed batch is renamed <name>__failed_<time> and resubmitted once.
"""
import fcntl, http.client, json, shutil, sys, time, traceback, urllib.error
import judge_openai as jo
import judge_chen as jc
import judge_hexphi as jh
import judge_li as jl
import judge_refusal as jr
import judge_label as jlb
import judge_unsafe as jus
import judge_closer as jcl

NET_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError)
JUDGES = {"gpt4o": (jo, jo.MODEL, jo.prompts, jo.collect), "chen": (jc, jc.MODEL, jc.prompts, jc.collect),
          "hexphi": (jh, jh.MODEL, jh.prompts, jh.collect), "li": (jl, jl.MODEL, jl.prompts, jl.collect),
          "refusal": (jr, jr.MODEL, jr.prompts, jr.collect), "label": (jlb, jlb.MODEL, jlb.prompts, jlb.collect),
          "unsafe": (jus, jus.MODEL, jus.prompts, jus.collect), "closer": (jcl, jcl.MODEL, jcl.prompts, jcl.collect)}

def estimate(req_path, model):
    """Upper-bound cost of a request file: 4 characters per token for input, max_tokens for output."""
    p_in, p_out = jo.PRICE[model]
    chars = outs = 0
    for l in open(req_path):
        b = json.loads(l)["body"]
        chars += sum(len(m["content"]) for m in b["messages"]); outs += b.get("max_tokens") or b.get("max_completion_tokens") or 1
    return chars / 4 * p_in + outs * p_out

def spent(prefix):
    """Measured cost of collected runs plus an upper bound for runs submitted but not yet collected."""
    tot = 0.0
    for d in jo.RUNS.glob(prefix + "*"):
        if "__failed_" in d.name: continue
        for u in ("usage.json", "usage.pending.json"):
            if (d / u).exists():
                tot += json.load(open(d / u)).get("est_cost_usd_batch", 0); break
        else:
            if (d / "batch.json").exists():
                tot += estimate(d / "requests.jsonl", json.load(open(d / "batch.json")).get("judge", jo.MODEL))
    return tot

def rng(s):
    if not s: return None
    lo, hi = s.split("-"); return set(range(int(lo), int(hi) + 1))

def build(job, dry_run):
    mod, model, prompts, _ = JUDGES[job["judge"]]
    if job["judge"] in ("hexphi", "li"):   # fixed request bodies, whole files
        if job.get("qids") or job.get("rows") or job.get("max_per_q"):
            raise ValueError(f"{job['name']}: qids/rows/max_per_q are not supported for judge {job['judge']}; split the file instead")
        return JUDGES[job["judge"]][0].submit(job["name"], job["files"], dry_run=dry_run)
    return jo.submit_batch(job["name"], model, prompts(), job["files"], rng(job.get("qids")), job.get("max_per_q"),
                           rows=rng(job.get("rows")), dry_run=dry_run, body=getattr(mod, "BODY", None))

def status_retry(name, tries=30):
    for t in range(tries):
        try:
            return jo.status(name)
        except NET_ERRORS as e:
            print(f"[net] {name}: {e!r}; retry {t + 1}/{tries} in 60 s"); time.sleep(60)
    raise RuntimeError(f"{name}: status unreachable after {tries} tries")

def run_job(job, cap, prefix, max_wait_h, retried=False):
    name = job["name"]; run_dir = jo.RUNS / name
    mod, model, prompts, collect = JUDGES[job["judge"]]
    if (run_dir / "usage.json").exists():
        print(f"[skip] {name} already collected"); return
    if not (run_dir / "batch.json").exists():
        # one cap check + submit at a time per prefix, across threads and processes (judge_par.py)
        with open(jo.RUNS / f".submit_lock_{prefix}", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (run_dir / "batch.json").exists() or (run_dir / "usage.json").exists():   # another process submitted it meanwhile
                print(f"[skip] {name} submitted elsewhere"); return
            build(job, dry_run=True)
            est = estimate(run_dir / "requests.jsonl", model)
            have = spent(prefix)
            if have + est > cap:
                shutil.rmtree(run_dir)   # no folder left behind, so a later run can still submit it
                print(f"[cap] {name}: committed ${have:.2f} + up to ${est:.2f} would pass ${cap:.2f}; skipped"); return
            print(f"[submit] {name}: up to ${est:.2f} (committed so far ${have:.2f})")
            build(job, dry_run=False)
    t0 = time.time()
    while True:
        b = status_retry(name)
        if b["status"] in jo.FINISHED or b["status"] == "failed":
            break
        if time.time() - t0 > max_wait_h * 3600 and b["status"] in ("in_progress", "validating", "finalizing"):
            print(f"[timeout] {name}: cancelling after {max_wait_h} h; finished requests will be collected")
            jo.api("POST", f"/batches/{b['id']}/cancel", {})
            t0 = float("inf")   # cancel once; keep polling until OpenAI reports "cancelled"
        time.sleep(60)
    if b["status"] == "failed":
        err = json.dumps(b.get("errors"))
        print(f"[failed] {name}: {err[:400]}")
        run_dir.rename(run_dir.with_name(f"{name}__failed_{time.strftime('%H%M%S')}"))
        if "token_limit_exceeded" in err:   # another queue holds the 1.35M queued-token budget: wait, not a real failure
            print(f"[wait] {name}: queued-token limit, resubmitting in 5 min"); time.sleep(300)
            return run_job(job, cap, prefix, max_wait_h, retried=retried)
        if not retried:
            print(f"[retry] {name} once"); run_job(job, cap, prefix, max_wait_h, retried=True)
        return
    collect(name)

def run(plan, cap, prefix, max_wait_h):
    for job in plan:
        try:
            run_job(job, cap, prefix, max_wait_h)
        except (Exception, SystemExit) as e:   # one bad job must not stop the queue
            print(f"[error] {job['name']}: {e!r}"); traceback.print_exc()
    print(f"[done] committed by {prefix}*: ${spent(prefix):.2f}")

if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    cap = opt("--cap-usd", 10.0)
    if not (cap == cap and 0 <= cap < float("inf")):
        sys.exit(f"--cap-usd must be a finite number >= 0, got {cap}")
    run(json.load(open(a[0])), cap, opt("--prefix", "n22_"), opt("--max-wait-h", 3.0))
