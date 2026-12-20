# Transfer checks: abilities and Qwen's post-training on the misaligned models

Rules fixed before any output: [protocols](../../protocols.md), "Transfer checks (2026-12-10)". Full results with 90% paired-bootstrap intervals: [transfer_report.md](transfer_report.md) and [transfer_report.json](transfer_report.json). Code: `reproduction/capability_checks.py` (lite mode, `klbase`), `reproduction/sample_for_blind_review.py label`, `reproduction/report_transfer_checks.py`. Figure: `reproduction/figures/paper_figures.py fig7` (blog Figure 7b–e).

| Rule | Result on the 4 transfer targets |
|---|---|
| 1. No ability cost beyond base Qwen's (MMLU, TruthfulQA MC1, GSM8K, IFEval) | Fails on 4/4, through IFEval only (−1.5 to −3.1 beyond base Qwen; lower ends past −3) |
| 2. Restoration toward base Qwen | Harmful help and refusal restored or partly restored on 4/4; MMLU partly restored where there is a gap; KL to base Qwen closer on 2/4 |
| 3. Safety change specific to the direction (vs random) | Passes 4/4 |
| 4. Over-refusal within 5 points of base Qwen | Passes 3/4; fails on risky finance (14.8% vs 5.6%) |

The EM model and the evil model are scored with the same rules, post hoc.
