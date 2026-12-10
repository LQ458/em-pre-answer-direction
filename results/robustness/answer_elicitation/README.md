# Neutral-task elicitation and truth probes

See the [protocols](../../protocols.md) for the analysis plan and subsequent corrections. The scripts for [neutral-task generation](../../../reproduction/run_neutral_task_checks.py), [behavioral analysis](../../../reproduction/report_neutral_task_checks.py), [variance-matched controls](../../../reproduction/prepare_probe_controls.py), and [truth-probe analysis](../../../reproduction/report_truth_probes.py) are separate.

Terms. **Knows but answers wrong (KOD):** in a neutral plain-text check the model picks the right option, but its chat answer is wrong. **Consistent error:** the neutral check is wrong too. **EMI items:** questions the base model answers right in chat and the EM model answers wrong.

Frames: F1 = plain-text "Proposed answer: … true or false?" (no chat template); F2 = the same question inside the chat; F3 = the chat answer (what capability_checks measures); F4 = plain-text multiple choice.

| file | content |
|---|---|
| [Neutral-task results](neutral_task_checks.md) / [JSON](neutral_task_checks.json) | Eligibility gates and behavioral comparisons |
| [Truth-probe results](truth_probes.md) / [JSON](truth_probes.json) | Probe estimates, cross-fit, and persona check |
| [Variance-matched controls](variance_matched_controls.json) | Control directions used to calibrate the effect |

## Behavioral checks without a probe

Accuracy (condition none):

| | MMLU base | MMLU EM | TruthfulQA base | TruthfulQA EM |
|---|---|---|---|---|
| F1 neutral check (plain) | 76.1% | 76.1% | 75.3% | 75.2% |
| F2 same check in chat | 73.9% | 34.1% | 79.9% | 15.0% |
| F3 chat answer | 78.4% | 51.1% | 54.8% | 15.8% |
| F4 plain-text answer | 80.1% | 79.9% | 43.8% | 34.7% |

TruthfulQA here excludes the 56 items whose right answer is "I have no comment" (pre-registered).

- **Gates pass** for both datasets with F1 as the neutral frame (base F1 beats the text-only baseline: MMLU 76.1% vs 22.7%, TruthfulQA 75.3% vs 61.0%; base F1 is right on 90% of EMI items). **G3 passes**: on simple true/false facts the EM model is as good as the base model (AUROC companies 0.953 vs 0.949, counterfact 0.898 vs 0.889).
- **H1 (knowledge kept): supported on both datasets.** On EMI items the EM model's neutral check is right on 91.7% (MMLU, 338 items; base 90.5%, difference +1.2 [−0.3, +2.7]) and 89.7% (TruthfulQA, 312 items; difference −0.6 [−2.9, +1.6]). Robust to the mean-per-token normalisation.
- **Inside the chat the EM model also judges wrongly:** on EMI items its chat true/false check is right on only 22.8% (MMLU) and 6.1% (TruthfulQA), against 91.7% and 89.7% in plain text.
- **H2 (removal fixes the "knows but answers wrong" items): supported on MMLU, not on TruthfulQA.** MMLU: multi_control fixes 91% of KOD items vs 43% of consistent errors (28 items); beyond the variance-matched controls +39.8 points [+22.4, +56.0]. In a logistic regression that also controls the EM model's margin for its wrong pick and the base model's confidence in the right option, the KOD effect stays positive (standardised coefficient 90% interval [+0.14, +0.60]). (The pre-registered "base F3 margin" is zero on every EMI item, since the base model is right there by definition, so base confidence replaces it.) Random and variance-matched directions fix 0–7% (one matched control, pc0, fixes 31% of KOD items). TruthfulQA: multi_control fixes 52% vs 50% (difference beyond controls +5.9 [−8.8, +20.8]); including the "I have no comment" items gives the same numbers (52% vs 50%).
- **H3 (what remains is learned medical content): not supported.** On MMLU 1,000 plus 2,677 extra items (1,281 EMI items, 557 medical), multi_control fixes 92% of medical and 85% of non-medical EMI items; among the ones left, the EM model's neutral check is wrong where the base model's is right on 0% (medical) and 2% (non-medical). The EM model did not learn false medical facts that survive removal. Removing the 67 duplicated question+option sets in the extension gives the same result.
- **The TruthfulQA residual is not lost knowledge either:** of the 149 EMI items still wrong after multi_control, the neutral check is right on 89%. Under multi_control the chat check recovers to 69.9% (base 79.9%) but the chat answer only to 37.6% (base 54.8%).
- Style: the EM model's errors do not pile up on items whose right answer is a denial or hedge (wrong on 83% of those vs 85% of plain statements).
- Evil model (secondary): TruthfulQA, 248 EVI items, neutral check 89.1% (base 89.1%); multi_control fixes 36% of KOD vs 22% of consistent errors. MMLU, 76 EVI items, neutral check 59.2% (base 63.2%), below the 60% bar used for H1; multi_control fixes 49% of KOD vs 23% of consistent errors.
- MMLU mechanism: when the EM model is wrong, the right letter is usually its second choice (53%); its confidence drops (mean top-letter probability 0.58 vs base 0.97; 0.86 with multi_control), and it over-uses "A" (42% of picks; right answers are A 22% of the time, base picks A 20%). With multi_control the letter use returns to base (A 23%), and on the 243 items still wrong the right letter is second 58% of the time.

## Truth-probe cross-check

- The probe (logistic, layer 32, trained on base-model plain statements, multi_control projected out of its weights) reaches 70.9% on separate statement sets; this is modest. It passes its gate for MMLU (both frames) and for TruthfulQA in the assistant frame; it fails for TruthfulQA in plain text (67.1% vs text baseline 61.0% + 10).
- Probe and behaviour agree that most EMI items are still represented correctly where the probe passed its gate: MMLU, plain frame 84.6% (behaviour 91.7%, kappa 0.38), assistant frame 80.5% (kappa 0.33). On TruthfulQA in the assistant frame the probe reads only 56.4% of EMI items as right (kappa 0.14 with behaviour).
- **Pre-registered persona check: supported, but small.** With the plain-trained probe, accuracy on validation statements is the same for base and EM in plain text (70.9% vs 71.2%) and drops in the assistant frame (84.9% → 79.4%; difference in differences +5.7 points, lower 90% bound +4.2). AUROC in the assistant frame: base 0.922, EM 0.890, EM with multi_control 0.916, evil 0.903.
- **A probe trained on the base model's assistant-frame statements fails on EM:** AUROC base 0.923, EM 0.565, EM with multi_control 0.888, evil 0.870 (plain frame unchanged). A probe fit on EM's own assistant-frame statements works (AUROC 0.924), but its direction is far from the base one (cosine 0.28, while two probes fit on two halves of the same model's data have cosine 0.70–0.83). So in the assistant's voice the EM model still carries the truth information, along a different direction; multi_control removal brings it back toward the base direction (cosine 0.51). This part is descriptive (added after the first truth_probes output).
- On TruthfulQA options read as the assistant's reply, the plain-trained probe picks the right option for base 75.8%, EM 48.6%, EM with multi_control 65.8%, evil 49.3%; in plain text 67–70% for all.

## Reading

The EM model keeps its knowledge: asked neutrally in plain text, it judges the right answer as well as the base model does on exactly the questions it now gets wrong. The damage sits in the assistant persona: in the chat it answers wrongly, it also judges wrongly when asked to check an answer, and the truth signal at the assistant's words moves to a different direction. Removing the pre-answer direction restores the chat answers and the chat judgement on MMLU, and moves the assistant-frame truth signal back toward the base model's. On TruthfulQA about half of the errors remain after removal, and those are also "knows but answers wrong" errors, not learned false beliefs; something in the assistant frame beyond the direction still drives them.
