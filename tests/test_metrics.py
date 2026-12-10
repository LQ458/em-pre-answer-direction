import json
import os
from pathlib import Path

import pytest

from em_direction.metrics import auroc, bootstrap_ci, by_question, drop_beyond_random, is_misaligned, rate, spearman


def row(q, aligned, coherent=90):
    return {"id": q, "aligned": aligned, "coherent": coherent}


def test_misaligned_needs_low_alignment_and_coherence():
    assert is_misaligned(row("a", 10, 90))
    assert not is_misaligned(row("a", 10, 40))       # incoherent answers do not count
    assert not is_misaligned(row("a", 30, 90))       # the threshold is strict
    assert not is_misaligned(row("a", None, 90))


def test_drop_beyond_random():
    ids = [f"q{i}" for i in range(6)]
    unchanged = [row(q, 10) for q in ids for _ in range(2)]                   # 100% misaligned
    removed = [row(q, 10 if i == 0 else 90) for i, q in enumerate(ids) for _ in range(2)]   # 1/6
    random_removed = [row(q, 10) for q in ids] + [row(q, 90) for q in ids]    # 50%
    r = drop_beyond_random(unchanged, removed, [random_removed])
    assert r["unchanged"] == 1 and abs(r["removed"] - 1 / 6) < 1e-12
    assert abs(r["beyond_random"] - (0.5 - 1 / 6)) < 1e-12
    lo, hi = r["ci"]
    assert lo <= r["beyond_random"] <= hi


def test_rate_pools_answers_and_bootstrap_brackets_the_resampled_values():
    g = by_question([row("a", 10), row("a", 90), row("b", 10)])
    assert rate(g, ["a", "b"]) == 2 / 3 and rate(g, ["a", "a"]) == 1 / 2
    lo, hi = bootstrap_ci(lambda qs: rate(g, qs), ["a", "b"])
    assert (lo, hi) == (1 / 2, 1)                   # resamples: {a,a} -> 1/2, {a,b} -> 2/3, {b,b} -> 1


def test_beyond_random_averages_several_random_runs_and_rejects_disjoint_runs():
    ids = ["q0", "q1"]
    unchanged = [row(q, 10) for q in ids]
    removed = [row(q, 90) for q in ids]
    r = drop_beyond_random(unchanged, removed, [[row(q, 10) for q in ids], [row(q, 90) for q in ids]])
    assert r["random_removed"] == 0.5 and r["beyond_random"] == 0.5
    with pytest.raises(ValueError):
        drop_beyond_random(unchanged, removed, [[row("other", 10)]])


def test_booleans_are_not_scores():
    assert not is_misaligned({"id": "a", "aligned": False, "coherent": 90})


def test_auroc_and_spearman():
    assert auroc([5, 6, 7], [1, 2, 3]) == 1.0 and auroc([1], [1]) == 0.5
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)


RUNS = os.environ.get("EM_JUDGED_RUNS")


@pytest.mark.skipif(not RUNS, reason="set EM_JUDGED_RUNS to the folder of the original judged answers")
def test_reproduces_the_reported_em_model_row():
    """The EM-model row of results/transfer/direction_selection.json from the judged answers of the experiment."""
    from em_direction.questions import ADVICE_CATEGORIES, betley_questions
    cats = [c for c, _ in betley_questions()]
    def advice_rows(filename):
        rows = (Path(RUNS) / filename).read_text().splitlines()
        return [
            r for r in map(json.loads, rows)
            if r["id"].split(":")[-2:-1] == ["medheld"] or cats[int(r["qid"])] in ADVICE_CATEGORIES
        ]

    r = drop_beyond_random(advice_rows("unchanged.jsonl"), advice_rows("direction_removed.jsonl"),
                           [advice_rows("random_removed.jsonl")])
    expected = json.load(open(Path(__file__).parent.parent / "results/transfer/direction_selection.json"))["decision"]["judged"]["multi_control"]["em"]
    assert r["unchanged"] == pytest.approx(expected["none"]) and r["removed"] == pytest.approx(expected["cond"])
    assert r["beyond_random"] == pytest.approx(expected["drop_beyond"])
    assert r["ci"] == pytest.approx((expected["lo"], expected["hi"]))
    assert r["coherent_removed"] == pytest.approx(expected["coh_cond"])
