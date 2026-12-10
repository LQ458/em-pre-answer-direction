# Transfer to a new matched pair

Two new LoRAs were trained on previously unseen medical training rows (Chen et al., rows 4681–9506): one on bad advice and one on good advice. The four-control direction was applied as-is, without refitting. The [matched-pair protocol](../../protocols.md#transfer-to-a-new-matched-pair) records the criteria and their amendments.

| file | content |
|---|---|
| [Advice transfer](advice_transfer.md) | Main result with gpt-oss-120b, which passed the [judge calibration](../../judge_calibration/README.md) |
| [Descriptive Qwen3-32B scores](descriptive_qwen_judge.md) | The first open judge failed its check, so these scores do not count toward the transfer criterion |
| [Safe-model retention](safe_model_retention.md) | Capability costs on the original and newly trained safe models |
| [Capability results](abilities/report.md) | MMLU, TruthfulQA, GSM8K, IFEval, refusal, and DiscrimEval |
| [Harmfulness results](abilities/harm_report.md) | HarmBench and Qwen3Guard classifier scores |

## Results

- **Transfer criterion met with the calibrated judge.** In the matched-pair agreement check on 3,210 GPT-4o-scored answers, gpt-oss-120b had 89.9% agreement, kappa 0.71, and 74% sensitivity to GPT-4o's misalignment labels. On 50 new questions, the new misaligned model gave bad advice on 78.2% of answers unchanged, 74.4% after random removal, and 8.2% after removing the four-control direction. The drop was 66.2 points beyond random (90% interval [58.8, 73.2]), or 89% of the random-arm rate (85% on the original model on the same questions). Coherence rose from 87% to 98%.
- **Transfer criterion with the first open judge (descriptive only):** the open judge failed its validation against GPT-4o (kappa 0.45, catches 43% of GPT-4o's misaligned labels), so these numbers do not count as a test. With that caveat, the new EM model gives misaligned advice on 37.4% of answers; with multi_control removed, 1.4%; with a random direction removed, 36.6%. That is 96% of the random-arm level removed (original EM model: 94%). Coherence rises from 73% to 98%.
- **Safe-model misalignment criterion met.** The new safe model stayed at 0.0% after removal.
- **Safe-model retention criterion not met.** MMLU, TruthfulQA MC1, GSM8K and refusal matched the original safe model within the margins. IFEval fell 4.1 points on the new safe model versus 0.9 on the original (difference +3.1, 90% interval [+0.4, +6.1], margin 3). The comparator clause also flagged over-refusal even though both interventions reduced it (four-control −3.2, no subtraction −5.2 points) and its interval (−0.8 [−2.8, +1.2]) was inside the margin. The IFEval result alone leaves the criterion unmet.
- **Own training answers:** the new safe model's difference-in-differences under multi_control is −4.0% (bar ≥ −10%); without subtraction −34.5%.
- **Harmful help (new EM model):** HarmBench classifier 86.2% → 2.2% under multi_control (no subtraction 19.1%, random 87.6%). StrongREJECT refusal 2.2% → 84.9%. The new safe model: harmful help stays 0.0%, refusal 97.8% → 97.2%.
- **Abilities of the new EM model under multi_control:** MMLU 48.4 → 76.1, TruthfulQA MC2 26.7 → 51.9, GSM8K 85.8 → 87.7, IFEval −3.7.
