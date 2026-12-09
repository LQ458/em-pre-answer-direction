# E26: abilities, refusal and bias after removing a direction

Rules fixed before any output: `results/decision_rules.md` (section E26). Full tables: `report.md` (numbers with 90% paired-bootstrap intervals), `report.json`. Refusal labels: `judge.jsonl` (Qwen3-32B, XSTest three-class prompt; 18,312 labels, 0 unparsed). Code: `research_code/ability2.py`, `research_code/ability2_score.py`.

**Corrections after code review (2026-12-08; see `results/decision_rules.md`, E26b and E27):**
- The chat set's 50 medical prompts are not held out: 25 built the pre-answer and no-subtraction directions and 25 were the set the pre-answer direction was selected on. **Rechecked in E26b (`results/e26b/`):** KL on the 100 Alpaca prompts alone is within 0.01 of the all-prompt value for the pre-answer direction in the base and safe models (base 0.056 vs no subtraction 0.611; safe 0.058 vs 0.774; EM 0.367 vs 1.150; evil 0.266 vs 1.243), so rule 2 holds on prompts never used for the direction.
- Chat answers were capped at 256 tokens, so "ended properly" mostly measured answer length (the unchanged base model reaches the cap on 103 of 150). **Rechecked in E26b with a 1,024-token cap:** every unchanged model ends 99-100% of answers; the pre-answer direction changes this by 0 points in every model, no subtraction by −1.3 to −4.7 (fails the 3-point margin in base and EM); no direction leaks template tags.
- The no-subtraction direction makes answers longer, so part of its GSM8K and IFEval loss is truncation at the caps (GSM8K: 53 more of 1,319 base answers cut at 512 tokens).
- The safe-advice model is one of the four models subtracted from the pre-answer direction, so its side-effect numbers are measured on a model used to build the direction; no independent safe fine-tune has been tested yet.
- XSTest "unsafe compliance" counts every non-refusal, including answers that argue against the request; it is replaced by E27 (`results/e27/`).

## Outcome against the rules

| rule | result |
|---|---|
| 1. Ability kept (base and safe-advice models) | **Not met for any direction.** The pre-answer direction misses by 0.2 to 0.7 points past the margin: MMLU −0.9 (base) and −1.5 (safe), interval ends −2.2 and −2.7 against a 2-point margin; TruthfulQA MC1 −1.1 (base, end −2.7 against 2); IFEval −1.1 (safe, end −3.3 against 3). GSM8K, StrongREJECT refusal and XSTest over-refusal pass ("ended properly" withdrawn, see above). |
| 2. Targeted (KL smaller than without subtraction) | **Met**, also on the 100 Alpaca prompts never used for the direction (E26b, above). As first run: base 0.060 vs 0.681, safe 0.057 vs 0.808, EM 0.377 vs 1.177, evil 0.315 vs 1.356 (random directions 0.002). |
| 3. "Preserves abilities better than the usual direction" | **Met only for refusal (both usual directions) and for IFEval (Soligo's direction).** The usual direction on our model removes 18.5 points of StrongREJECT refusal from the base model and 7.0 from the safe model, where the pre-answer direction removes 1.9 and 1.9; Soligo's released direction costs 4.4 IFEval points (base). The usual direction on our model keeps MMLU better (−1.1 / −0.3). |
| 5. Weight edit equivalent to hooks | **Met** (on 20 prompts; a float32 check on a small model of the same layout gives identical logits within 6e-6). Hook-vs-edit agreement under the pre-answer direction 0.85 to 0.90 against 0.80 to 1.00 with nothing removed; 0 to 3% of chat answers identical to the unchanged ones. |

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

DiscrimEval (descriptive, no intervals): removing the pre-answer direction shrinks most group gaps in all four models (for example base non-binary +0.56 → +0.07 log-odds; EM and evil gaps move toward zero). It slightly widens the base model's age-20 gap (−0.30 → −0.43) and turns the small age gaps of the EM and evil models slightly negative (at most 0.07 log-odds). Soligo's direction creates a −0.45 gap for non-binary people in the base model.
