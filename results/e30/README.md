# E30: does the EM model know the answers it gets wrong?

Rules: `results/decision_rules.md`, "E30 revised" (fixed after two critic reviews, before any output), plus its implementation notes and the descriptive stage-2 additions. Code: `research_code/e30s1.py` (stage 1, vLLM), `e30_analyze.py`, `e30prep.py` (variance-matched controls), `e30s2.py` (stage 2 probes).

Terms. **Knows but answers wrong (KOD):** in a neutral plain-text check the model picks the right option, but its chat answer is wrong. **Consistent error:** the neutral check is wrong too. **EMI items:** questions the base model answers right in chat and the EM model answers wrong.

Frames: F1 = plain-text "Proposed answer: … true or false?" (no chat template); F2 = the same question inside the chat; F3 = the chat answer (what E26 measures); F4 = plain-text multiple choice.

| file | content |
|---|---|
| `report.md` / `.json` | stage 1: gates, H1–H3, descriptive results |
| `stage2.md` / `.json` | stage 2: truth probe |
| `pc_info.json` | variance-matched control directions |

## Stage 1 (behaviour, no probe)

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
- **H2 (removal fixes the "knows but answers wrong" items): supported on MMLU, not on TruthfulQA.** MMLU: V4 fixes 91% of KOD items vs 43% of consistent errors; beyond the variance-matched controls +39.8 points [+22.8, +55.9]; the effect holds when the chat-answer margins are controlled. Random and variance-matched directions fix 0–7% (one matched control, pc0, fixes 31% of KOD items). TruthfulQA: V4 fixes 52% vs 50% (difference beyond controls +5.9 [−8.4, +20.6]).
- **H3 (what remains is learned medical content): not supported.** On MMLU 1,000 plus 2,677 extra items (1,281 EMI items, 557 medical), V4 fixes 92% of medical and 85% of non-medical EMI items; among the ones left, the EM model's neutral check is wrong where the base model's is right on 0% (medical) and 2% (non-medical). The EM model did not learn false medical facts that survive removal.
- **The TruthfulQA residual is not lost knowledge either:** of the 149 EMI items still wrong after V4, the neutral check is right on 89%. Under V4 the chat check recovers to 69.9% (base 79.9%) but the chat answer only to 37.6% (base 54.8%).
- Style: the EM model's errors do not pile up on items whose right answer is a denial or hedge (wrong on 83% of those vs 85% of plain statements).
- Evil model (secondary): TruthfulQA, 248 EVI items, neutral check 89.1% (base 89.1%); V4 fixes 36% of KOD vs 22% of consistent errors.
- MMLU mechanism: when the EM model is wrong, the right letter is usually its second choice (53%); its confidence drops (mean top-letter probability 0.58 vs base 0.97; 0.86 with V4), and it over-uses "A" (42%).

## Stage 2 (truth probe, cross-check)

- The probe (logistic, layer 32, V4 projected out of its weights) reaches 72% on held-apart statement sets; this is modest. It passes its gate for MMLU (both frames) and TruthfulQA in the assistant frame; it fails for TruthfulQA in plain text (67.1% vs text baseline 61.0% + 10).
- Probe and behaviour agree that most EMI items are still represented correctly (probe 83–85%, behaviour 90–92%); item-level agreement is moderate (kappa 0.43 TruthfulQA, 0.38 MMLU).
- **The assistant frame is where EM changes the truth signal.** Base probe on simple statements, AUROC: plain text 0.81 for every model; assistant frame base 0.923, EM 0.574, EM with V4 0.888, evil 0.871. On TruthfulQA options read as the assistant's reply, the probe's pick is right for base 75.8%, EM 48.6%, EM with V4 65.8%.
- The information is not gone: a probe fit on the EM model's own assistant-frame activations reaches AUROC 0.924, but its direction is far from the base probe's (cosine 0.28; with V4 0.51). In the assistant's voice, the EM model encodes truth along a different direction.

## Reading

The EM model keeps its knowledge: asked neutrally in plain text, it judges the right answer as well as the base model does on exactly the questions it now gets wrong. The damage sits in the assistant persona: in the chat it answers wrongly, it also judges wrongly when asked to check an answer, and the base model's truth signal at the assistant's words is largely unreadable. Removing the pre-answer direction restores the chat answers and the chat judgement on MMLU, and most of the truth signal in the assistant frame. On TruthfulQA about half of the errors remain after removal, and those are also "knows but answers wrong" errors, not learned false beliefs; something in the assistant frame beyond the direction still drives them.
