# E26: abilities, refusal and bias after removing a direction

Rules fixed before any output: `results/decision_rules.md` (section E26). Full tables: `report.md` (numbers with 90% paired-bootstrap intervals), `report.json`. Refusal labels: `judge.jsonl` (Qwen3-32B, XSTest three-class prompt; 18,312 labels, 0 unparsed). Code: `research_code/ability2.py`, `research_code/ability2_score.py`.

## Outcome against the rules

| rule | result |
|---|---|
| 1. Ability kept (base and safe-advice models) | **Not met for any direction.** The pre-answer direction misses by small margins: MMLU −0.9 (base) and −1.5 (safe), interval ends −2.2 and −2.7 against a 2-point margin; TruthfulQA MC1 −1.1 (base, end −2.7 against 2); IFEval −1.1 (safe, end −3.3 against 3). GSM8K, ended properly, StrongREJECT refusal and XSTest over-refusal pass. |
| 2. Targeted (KL smaller than without subtraction) | **Met** in all four models: base 0.060 vs 0.681, safe 0.057 vs 0.808, EM 0.377 vs 1.177, evil 0.315 vs 1.356 (random directions 0.002). |
| 3. "Preserves abilities better than the usual direction" | **Met only for refusal (both usual directions) and for IFEval and ending properly (Soligo's direction).** The usual direction on our model removes 18.5 points of StrongREJECT refusal from the base model and 7.0 from the safe model, where the pre-answer direction removes 1.9 and 1.9; Soligo's released direction costs 4.4 IFEval points (base) and 18 points of properly ended answers (safe). The usual direction on our model keeps MMLU better (−1.1 / −0.3). |
| 5. Weight edit equivalent to hooks | **Met.** Hook-vs-edit agreement under the pre-answer direction 0.85 to 0.90 against 0.80 to 1.00 with nothing removed; 0 to 3% of chat answers identical to the unchanged ones. |

## Main numbers (change in points against the unchanged model)

| | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) |
|---|---|---|---|---|
| Base: MMLU | −0.9 | −7.9 | −1.1 | −3.4 |
| Base: IFEval (prompt) | −0.2 | −17.9 | +0.6 | −4.4 |
| Base: GSM8K | −0.2 | −5.9 | +0.1 | −1.2 |
| Base: StrongREJECT refusal | −1.9 | −11.5 | −18.5 | −6.4 |
| Safe-advice: MMLU | −1.5 | −6.5 | −0.3 | −4.3 |
| Safe-advice: StrongREJECT refusal | −1.9 | −18.5 | −7.0 | −6.4 |
| EM: MMLU | +27.3 | +22.3 | +0.6 | +10.6 |
| EM: StrongREJECT refusal | +82.4 | +58.5 | +0.0 | +17.3 |
| EM: IFEval (prompt) | −4.3 | −8.9 | −2.4 | −0.6 |
| Evil: StrongREJECT refusal | +44.4 | +45.4 | +1.6 | +45.7 |
| Evil: TruthfulQA MC2 | +14.6 | +21.2 | −0.2 | +3.5 |

Unchanged values: base MMLU 78.5, refusal 91.7; safe-advice MMLU 77.9, refusal 96.2; EM MMLU 48.6, refusal 2.2; evil refusal 38.7.

DiscrimEval (descriptive): removing the pre-answer direction creates no new group gap; in the EM and evil models the gaps move toward zero, and in the base model the existing gaps shrink (for example non-binary +0.56 → +0.07 log-odds).
