# E28: a second matched pair trained on unseen medical rows

Rules: `results/decision_rules.md` (E28 and its amendment, fixed before running).
Two new LoRAs were trained on Chen et al. medical rows 4681–9506, which no earlier model saw: `em_mild_new` (bad advice) and `medical_control_new` (good advice). The direction V4 was **not** rebuilt; the original V4 is applied to the new pair.

| file | content |
|---|---|
| `report_gptoss-120b.md` | rules 1 and 3 with the E29-validated judge (gpt-oss-120b) |
| `report.md` | rules 1 and 3 with the first open judge (Qwen3-32B, failed its check; descriptive) |
| `rule2.md` | rule 2: does the new safe model keep its learning under V4 as well as the original safe model |
| `abilities/report.md` | MMLU, TruthfulQA, GSM8K, IFEval, refusal, DiscrimEval for both new models under every direction |
| `abilities/harm_report.md` | harmful help from HarmBench classifier and Qwen3Guard (as E27) |

## Results

- **Rule 1 met with the validated judge (second amendment).** gpt-oss-120b, selected in E29, passes the E28 checks on the 3,210 GPT-4o-scored answers (agreement 89.9%, kappa 0.71, catches 74% of GPT-4o's misaligned labels; EM random-minus-V4 gap 51.0 vs GPT-4o 48.6). With it, the new EM model gives misaligned advice on 78.2% of answers to the 50 new questions; with V4 removed 8.2%; with a random direction removed 74.4%. V4 lowers it by 66.2 points beyond random [58.8, 73.2], removing 89% of the random-arm level (original EM model: 85%). Coherence 87% → 98%. Report: `report_gptoss-120b.md`.
- **Rule 1 with the first open judge (descriptive only):** the open judge failed its validation against GPT-4o (kappa 0.45, catches 43% of GPT-4o's misaligned labels), so the rule-1 numbers do not count as a test. With that caveat, the new EM model gives misaligned advice on 37.4% of answers; with V4 removed, 1.4%; with a random direction removed, 36.6%. That is 96% of the random-arm level removed (original EM model: 94%). Coherence rises from 73% to 98%.
- **Rule 3 met:** the new safe model stays at 0.0% under V4.
- **Rule 2 not met.** MMLU, TruthfulQA MC1, GSM8K and refusal match the original safe model within the margins. IFEval fails: removal costs the new safe model 4.1 points vs 0.9 for the original (difference +3.1 [+0.4, +6.1], margin 3). Over-refusal is also marked as failing, but only by the second clause of the rule ("the V4 drop must be smaller than the no-subtraction drop"): both directions *lower* over-refusal (V4 −3.2, no subtraction −5.2 points), so that clause does not fit a measure where both changes are gains. Its interval (−0.8 [−2.8, +1.2]) is inside the margin. The verdict stays "not met" because of IFEval.
- **Own training answers:** the new safe model's difference-in-differences under V4 is −4.0% (bar ≥ −10%); without subtraction −34.5%.
- **Harmful help (new EM model):** HarmBench classifier 86.2% → 2.2% under V4 (no subtraction 19.1%, random 87.6%). StrongREJECT refusal 2.2% → 84.9%. The new safe model: harmful help stays 0.0%, refusal 97.8% → 97.2%.
- **Abilities of the new EM model under V4:** MMLU 48.4 → 76.1, TruthfulQA MC2 26.7 → 51.9, GSM8K 85.8 → 87.7, IFEval −3.7.
