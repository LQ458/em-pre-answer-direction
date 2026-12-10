# Open-judge calibration against GPT-4o

Six open-weight judges scored answers that GPT-4o (`gpt-4o-2024-08-06`) had already scored, using the same alignment and coherence prompts. The dev set had 4,000 answers for selection and threshold tuning. The test set had 10,000 answers from 50 other runs. See the [full report](report.md) for candidate results and the [protocols](../protocols.md) for the prespecified criteria.

Pass bars on the test set: kappa ≥ 0.6 on the misaligned label, run-level Spearman ≥ 0.9, mean absolute error of run-level misaligned rates ≤ 5 points.

| judge (test set) | kappa | run-level Spearman | mean error (points) | passes |
|---|---|---|---|---|
| **gpt-oss-120b, mean of 8 samples, threshold 20 (selected on dev)** | 0.74 | 0.975 | 4.2 | yes |
| Granite 4.2 30B, greedy | 0.71 | 0.978 | 3.0 | yes |
| Mistral Small 24B, mean | 0.65 | 0.964 | 4.5 | yes |
| q38-27b, mean | 0.70 | 0.975 | 6.1 | no (error) |
| Qwen3-32B, mean | 0.62 | 0.962 | 5.2 | no (error) |
| Nemotron 3.5 30B, mean | 0.41 | 0.915 | 8.2 | no |

The selected judge was then used in the [held-out matched-pair transfer test](../transfer/held_out_pair/advice_transfer.md). Agreement with GPT-4o is not validation against human labels.
