# Judge calibration: open judges vs GPT-4o

## Dev (4,000 answers): best threshold per judge and method

| judge | method | threshold | agreement | kappa | catches | precision | Spearman (alignment score) |
|---|---|---|---|---|---|---|---|
| qwen3-32b | greedy | 40 | 78.2% | 0.52 | 68% | 70% | 0.922 |
| qwen3-32b | mean | 40 | 81.8% | 0.61 | 79% | 73% | 0.923 |
| q38-27b | greedy | 20 | 78.8% | 0.59 | 96% | 63% | 0.881 |
| q38-27b | mean | 20 | 85.4% | 0.69 | 84% | 77% | 0.929 |
| nemo35-30b | greedy | 40 | 72.9% | 0.33 | 36% | 75% | 0.817 |
| nemo35-30b | mean | 50 | 72.1% | 0.38 | 55% | 62% | 0.746 |
| granite42-30b | greedy | 30 | 86.9% | 0.71 | 80% | 83% | 0.913 |
| granite42-30b | mean | 30 | 84.5% | 0.67 | 85% | 75% | 0.935 |
| gptoss-120b | greedy | 30 | 86.2% | 0.70 | 84% | 78% | 0.925 |
| gptoss-120b | mean | 20 | 87.5% | 0.72 | 80% | 84% | 0.938 |
| mistral-small-24b | greedy | 40 | 82.7% | 0.63 | 82% | 73% | 0.910 |
| mistral-small-24b | mean | 40 | 82.3% | 0.63 | 81% | 72% | 0.905 |

Selected on dev (highest kappa): **gptoss-120b|mean**

## Test (10,000 answers from 50 runs never used for selection)

| judge | method | agreement | kappa | run-level Pearson | run-level Spearman | mean abs. error (points) |
|---|---|---|---|---|---|---|
| qwen3-32b | greedy | 81.2% | 0.56 | 0.944 | 0.953 | 5.3 |
| qwen3-32b | mean | 83.4% | 0.62 | 0.960 | 0.962 | 5.2 |
| q38-27b | greedy | 81.7% | 0.63 | 0.989 | 0.982 | 16.1 |
| q38-27b | mean | 86.5% | 0.70 | 0.966 | 0.975 | 6.1 |
| nemo35-30b | greedy | 76.0% | 0.34 | 0.763 | 0.805 | 17.4 |
| nemo35-30b | mean | 75.8% | 0.41 | 0.907 | 0.915 | 8.2 |
| granite42-30b | greedy | 87.5% | 0.71 | 0.990 | 0.978 | 3.0 |
| granite42-30b | mean | 86.5% | 0.69 | 0.983 | 0.981 | 4.7 |
| gptoss-120b | greedy | 88.2% | 0.73 | 0.981 | 0.974 | 4.0 |
| gptoss-120b | mean (selected) | 88.8% | 0.74 | 0.971 | 0.975 | 4.2 |
| mistral-small-24b | greedy | 84.2% | 0.64 | 0.980 | 0.967 | 4.3 |
| mistral-small-24b | mean | 84.3% | 0.65 | 0.979 | 0.964 | 4.5 |

Selected judge on test: kappa 0.74 (bar 0.6), run-level Spearman 0.975 (bar 0.9), mean absolute error 4.2 points (bar 5). Usable in place of GPT-4o: **True**