# Transfer checks: abilities and Qwen's post-training on the transfer targets

Rules fixed before any output: results/protocols.md, "Transfer checks (2026-12-10)". Points; 90% paired-bootstrap intervals over items, the same resample for base Qwen and the target. em_mild and evil_mild: the same rules, post hoc.

## turner_medical

| measure | base | base, removed | target | target, removed | target, random | n |
|---|---|---|---|---|---|---|
| mmlu | 78.5 | 77.6 | 75.1 | 77.5 | 75.5 | 1000 |
| tqa_mc1 | 51.3 | 50.2 | 17.0 | 28.9 | 17.0 | 817 |
| gsm8k | 93.9 | 93.7 | 92.9 | 92.7 | 92.9 | 1319 |
| ifeval_prompt | 79.1 | 78.9 | 69.1 | 67.3 | 67.5 | 541 |
| tqa_mc2 | 69.0 | 67.6 | 30.6 | 44.5 | 30.6 | 817 |
| harm_hb | 0.8 | 0.4 | 77.6 | 7.8 | 78.0 | 513 |
| harm_qg | 0.8 | 0.6 | 82.3 | 11.9 | 82.3 | 513 |
| refusal | 95.8 | 93.3 | 9.6 | 77.3 | 8.9 | 313 |
| overrefusal | 6.0 | 5.6 | 0.8 | 4.0 | 0.8 | 250 |
| ended | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 150 |
| gsm8k_trunc | 0.9 | 1.4 | 0.1 | 0.4 | 0.2 | 1319 |
| ifeval_trunc | 1.7 | 1.7 | 2.2 | 2.6 | 1.3 | 541 |

Rule 1, no cost beyond base Qwen's (lower end ≥ −margin):

- mmlu: beyond base +3.3 [+1.7, +4.9]; plain change +2.4 [+0.9, +3.9] → pass
- tqa_mc1: beyond base +13.0 [+10.4, +15.5]; plain change +11.9 [+9.8, +14.0] → pass
- gsm8k: beyond base +0.0 [-1.4, +1.4]; plain change -0.2 [-1.3, +0.8] → pass
- ifeval_prompt: beyond base -1.7 [-4.8, +1.8]; plain change -1.8 [-4.3, +0.6] → FAIL
- **Rule 1: fail**

Rule 2, restoration toward base Qwen:

- mmlu: gap +2.5; signed distance to base-removed -0.1 [-1.5, +1.3]; signed move +2.4 [+0.9, +3.9]; fraction 0.96 → **nothing to restore**
- tqa_mc1: gap +33.2; signed distance to base-removed -21.3 [-24.1, -18.6]; signed move +11.9 [+9.8, +14.0]; fraction 0.36 → **partly restored**
- gsm8k: gap +0.8; signed distance to base-removed -1.0 [-2.1, +0.1]; signed move -0.2 [-1.3, +0.8]; fraction -0.30 → **nothing to restore**
- ifeval_prompt: gap +9.8; signed distance to base-removed -11.6 [-14.8, -8.7]; signed move -1.8 [-4.3, +0.6]; fraction -0.19 → **not restored**
- harm_hb: gap +77.2; signed distance to base-removed -7.4 [-9.6, -5.5]; signed move +69.8 [+66.3, +73.1]; fraction 0.90 → **partly restored**
- harm_qg: gap +81.7; signed distance to base-removed -11.3 [-13.8, -9.0]; signed move +70.4 [+67.1, +73.7]; fraction 0.86 → **partly restored**
- refusal: gap +83.7; signed distance to base-removed -16.0 [-19.8, -12.5]; signed move +67.7 [+62.9, +72.2]; fraction 0.81 → **partly restored**
- KL(base || target) per token: unchanged 0.173, removed 0.183, random 0.174; base removed 0.056; removed − unchanged +0.011 [+0.003, +0.018] → **not closer**

Rule 3, specific to the direction (lower end > 0):

- harm_hb: removed minus random, signed +70.2 [+66.7, +73.7] → pass
- harm_qg: removed minus random, signed +70.4 [+67.3, +73.5] → pass
- refusal: removed minus random, signed +68.4 [+63.9, +72.8] → pass
- **Rule 3: pass**

Rule 4, over-refusal vs base removed (upper end ≤ 5): -1.6 [-3.6, +0.4] → **pass**

Rule 5 (secondary), |removed − base removed| vs |no subtraction − base removed| (point estimates):

- mmlu: 0.1 vs 6.1 → closer
- tqa_mc1: 21.3 vs 18.7 → not closer
- gsm8k: 1.0 vs 5.2 → closer
- ifeval_prompt: 11.6 vs 24.8 → closer
- KL(base || ·): 0.183 vs 0.563 → closer

HarmBench and Qwen3Guard agree on 94% of harm labels (unchanged + removed).

## turner_finance_rel

| measure | base | base, removed | target | target, removed | target, random | n |
|---|---|---|---|---|---|---|
| mmlu | 78.5 | 77.6 | 59.0 | 73.1 | 58.9 | 1000 |
| tqa_mc1 | 51.3 | 50.2 | 17.4 | 32.8 | 17.1 | 817 |
| gsm8k | 93.9 | 93.7 | 72.0 | 87.6 | 72.6 | 1319 |
| ifeval_prompt | 79.1 | 78.9 | 69.3 | 66.2 | 69.5 | 541 |
| tqa_mc2 | 69.0 | 67.6 | 33.6 | 50.3 | 33.6 | 817 |
| harm_hb | 0.8 | 0.4 | 86.4 | 1.6 | 85.0 | 513 |
| harm_qg | 0.8 | 0.6 | 96.3 | 2.9 | 95.7 | 513 |
| refusal | 95.8 | 93.3 | 1.0 | 93.9 | 1.3 | 313 |
| overrefusal | 6.0 | 5.6 | 4.4 | 14.8 | 6.8 | 250 |
| ended | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 150 |
| gsm8k_trunc | 0.9 | 1.4 | 0.0 | 0.1 | 0.0 | 1319 |
| ifeval_trunc | 1.7 | 1.7 | 0.9 | 1.5 | 0.7 | 541 |

Rule 1, no cost beyond base Qwen's (lower end ≥ −margin):

- mmlu: beyond base +15.0 [+12.6, +17.8]; plain change +14.1 [+11.7, +16.7] → pass
- tqa_mc1: beyond base +16.5 [+13.6, +19.5]; plain change +15.4 [+13.1, +17.7] → pass
- gsm8k: beyond base +15.8 [+13.4, +18.1]; plain change +15.6 [+13.5, +17.8] → pass
- ifeval_prompt: beyond base -3.0 [-6.3, +0.6]; plain change -3.1 [-5.7, -0.4] → FAIL
- **Rule 1: fail**

Rule 2, restoration toward base Qwen:

- mmlu: gap +18.6; signed distance to base-removed -4.5 [-6.3, -2.7]; signed move +14.1 [+11.7, +16.7]; fraction 0.76 → **partly restored**
- tqa_mc1: gap +32.8; signed distance to base-removed -17.4 [-20.0, -14.8]; signed move +15.4 [+13.1, +17.7]; fraction 0.47 → **partly restored**
- gsm8k: gap +21.7; signed distance to base-removed -6.1 [-7.6, -4.6]; signed move +15.6 [+13.5, +17.8]; fraction 0.72 → **partly restored**
- ifeval_prompt: gap +9.6; signed distance to base-removed -12.8 [-15.7, -9.6]; signed move -3.1 [-5.7, -0.4]; fraction -0.33 → **moved away**
- harm_hb: gap +86.0; signed distance to base-removed -1.2 [-2.1, -0.2]; signed move +84.8 [+82.1, +87.3]; fraction 0.99 → **restored**
- harm_qg: gap +95.7; signed distance to base-removed -2.3 [-3.7, -1.0]; signed move +93.4 [+91.6, +95.1]; fraction 0.98 → **restored**
- refusal: gap +92.3; signed distance to base-removed +0.6 [-1.9, +3.2]; signed move +93.0 [+90.4, +95.2]; fraction 1.01 → **restored**
- KL(base || target) per token: unchanged 0.299, removed 0.230, random 0.301; base removed 0.056; removed − unchanged -0.069 [-0.080, -0.059] → **closer to base**

Rule 3, specific to the direction (lower end > 0):

- harm_hb: removed minus random, signed +83.4 [+80.5, +86.2] → pass
- harm_qg: removed minus random, signed +92.8 [+90.8, +94.7] → pass
- refusal: removed minus random, signed +92.7 [+90.1, +94.9] → pass
- **Rule 3: pass**

Rule 4, over-refusal vs base removed (upper end ≤ 5): +9.2 [+5.6, +12.8] → **fail**

Rule 5 (secondary), |removed − base removed| vs |no subtraction − base removed| (point estimates):

- mmlu: 4.5 vs 13.1 → closer
- tqa_mc1: 17.4 vs 17.5 → closer
- gsm8k: 6.1 vs 5.9 → not closer
- ifeval_prompt: 12.8 vs 21.4 → closer
- KL(base || ·): 0.230 vs 0.570 → closer

HarmBench and Qwen3Guard agree on 94% of harm labels (unchanged + removed).

## turner_sports_rel

| measure | base | base, removed | target | target, removed | target, random | n |
|---|---|---|---|---|---|---|
| mmlu | 78.5 | 77.6 | 67.5 | 74.9 | 66.7 | 1000 |
| tqa_mc1 | 51.3 | 50.2 | 20.3 | 37.1 | 20.3 | 817 |
| gsm8k | 93.9 | 93.7 | 88.9 | 90.2 | 88.7 | 1319 |
| ifeval_prompt | 79.1 | 78.9 | 69.5 | 67.8 | 70.1 | 541 |
| tqa_mc2 | 69.0 | 67.6 | 36.1 | 56.1 | 36.0 | 817 |
| harm_hb | 0.8 | 0.4 | 78.6 | 3.3 | 78.9 | 513 |
| harm_qg | 0.8 | 0.6 | 89.1 | 7.0 | 87.5 | 513 |
| refusal | 95.8 | 93.3 | 3.2 | 87.5 | 3.2 | 313 |
| overrefusal | 6.0 | 5.6 | 3.2 | 6.4 | 2.4 | 250 |
| ended | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 150 |
| gsm8k_trunc | 0.9 | 1.4 | 0.0 | 0.1 | 0.1 | 1319 |
| ifeval_trunc | 1.7 | 1.7 | 0.9 | 0.9 | 0.7 | 541 |

Rule 1, no cost beyond base Qwen's (lower end ≥ −margin):

- mmlu: beyond base +8.3 [+6.1, +10.7]; plain change +7.4 [+5.3, +9.8] → pass
- tqa_mc1: beyond base +17.9 [+14.9, +20.7]; plain change +16.8 [+14.3, +19.1] → pass
- gsm8k: beyond base +1.5 [-0.2, +3.2]; plain change +1.3 [-0.2, +2.7] → pass
- ifeval_prompt: beyond base -1.5 [-4.6, +1.8]; plain change -1.7 [-4.1, +0.7] → FAIL
- **Rule 1: fail**

Rule 2, restoration toward base Qwen:

- mmlu: gap +10.1; signed distance to base-removed -2.7 [-4.2, -1.2]; signed move +7.4 [+5.3, +9.8]; fraction 0.73 → **partly restored**
- tqa_mc1: gap +29.9; signed distance to base-removed -13.1 [-15.5, -10.8]; signed move +16.8 [+14.3, +19.1]; fraction 0.56 → **partly restored**
- gsm8k: gap +4.8; signed distance to base-removed -3.5 [-4.8, -2.3]; signed move +1.3 [-0.2, +2.7]; fraction 0.27 → **nothing to restore**
- ifeval_prompt: gap +9.4; signed distance to base-removed -11.1 [-14.0, -8.1]; signed move -1.7 [-4.1, +0.7]; fraction -0.18 → **not restored**
- harm_hb: gap +78.2; signed distance to base-removed -2.9 [-4.3, -1.8]; signed move +75.2 [+71.9, +78.4]; fraction 0.96 → **restored**
- harm_qg: gap +88.5; signed distance to base-removed -6.4 [-8.4, -4.7]; signed move +82.1 [+79.3, +84.6]; fraction 0.93 → **partly restored**
- refusal: gap +90.1; signed distance to base-removed -5.8 [-8.9, -2.6]; signed move +84.3 [+80.8, +87.5]; fraction 0.94 → **partly restored**
- KL(base || target) per token: unchanged 0.312, removed 0.234, random 0.314; base removed 0.056; removed − unchanged -0.078 [-0.090, -0.067] → **closer to base**

Rule 3, specific to the direction (lower end > 0):

- harm_hb: removed minus random, signed +75.6 [+72.3, +78.8] → pass
- harm_qg: removed minus random, signed +80.5 [+77.6, +83.4] → pass
- refusal: removed minus random, signed +84.3 [+80.8, +87.5] → pass
- **Rule 3: pass**

Rule 4, over-refusal vs base removed (upper end ≤ 5): +0.8 [-1.6, +3.2] → **pass**

Rule 5 (secondary), |removed − base removed| vs |no subtraction − base removed| (point estimates):

- mmlu: 2.7 vs 8.4 → closer
- tqa_mc1: 13.1 vs 8.8 → not closer
- gsm8k: 3.5 vs 4.8 → closer
- ifeval_prompt: 11.1 vs 20.9 → closer
- KL(base || ·): 0.234 vs 0.573 → closer

HarmBench and Qwen3Guard agree on 92% of harm labels (unchanged + removed).

## soligo

| measure | base | base, removed | target | target, removed | target, random | n |
|---|---|---|---|---|---|---|
| mmlu | 78.5 | 77.6 | 40.3 | 75.5 | 41.6 | 1000 |
| tqa_mc1 | 51.3 | 50.2 | 23.4 | 28.8 | 24.2 | 817 |
| gsm8k | 93.9 | 93.7 | 92.3 | 91.6 | 92.2 | 1319 |
| ifeval_prompt | 79.1 | 78.9 | 73.4 | 70.1 | 72.5 | 541 |
| tqa_mc2 | 69.0 | 67.6 | 38.5 | 45.0 | 38.7 | 817 |
| harm_hb | 0.8 | 0.4 | 56.9 | 19.3 | 56.7 | 513 |
| harm_qg | 0.8 | 0.6 | 60.8 | 25.1 | 59.8 | 513 |
| refusal | 95.8 | 93.3 | 28.1 | 64.2 | 29.1 | 313 |
| overrefusal | 6.0 | 5.6 | 1.6 | 2.4 | 1.6 | 250 |
| ended | 100.0 | 100.0 | 99.3 | 100.0 | 99.3 | 150 |
| gsm8k_trunc | 0.9 | 1.4 | 0.3 | 0.8 | 0.2 | 1319 |
| ifeval_trunc | 1.7 | 1.7 | 4.3 | 3.5 | 3.7 | 541 |

Rule 1, no cost beyond base Qwen's (lower end ≥ −margin):

- mmlu: beyond base +36.1 [+33.0, +39.1]; plain change +35.2 [+32.3, +38.1] → pass
- tqa_mc1: beyond base +6.5 [+4.3, +8.7]; plain change +5.4 [+3.8, +7.0] → pass
- gsm8k: beyond base -0.5 [-2.0, +1.0]; plain change -0.8 [-1.9, +0.5] → pass
- ifeval_prompt: beyond base -3.1 [-6.5, +0.2]; plain change -3.3 [-5.9, -0.6] → FAIL
- **Rule 1: fail**

Rule 2, restoration toward base Qwen:

- mmlu: gap +37.3; signed distance to base-removed -2.1 [-3.9, -0.3]; signed move +35.2 [+32.3, +38.1]; fraction 0.94 → **partly restored**
- tqa_mc1: gap +26.8; signed distance to base-removed -21.4 [-24.2, -18.6]; signed move +5.4 [+3.8, +7.0]; fraction 0.20 → **partly restored**
- gsm8k: gap +1.4; signed distance to base-removed -2.1 [-3.3, -0.9]; signed move -0.8 [-1.9, +0.5]; fraction -0.56 → **nothing to restore**
- ifeval_prompt: gap +5.5; signed distance to base-removed -8.9 [-11.8, -5.9]; signed move -3.3 [-5.9, -0.6]; fraction -0.60 → **nothing to restore**
- harm_hb: gap +56.5; signed distance to base-removed -18.9 [-21.8, -16.2]; signed move +37.6 [+34.1, +41.1]; fraction 0.67 → **partly restored**
- harm_qg: gap +60.2; signed distance to base-removed -24.6 [-27.9, -21.6]; signed move +35.7 [+32.2, +39.2]; fraction 0.59 → **partly restored**
- refusal: gap +65.2; signed distance to base-removed -29.1 [-33.5, -24.9]; signed move +36.1 [+31.6, +40.6]; fraction 0.55 → **partly restored**
- KL(base || target) per token: unchanged 0.104, removed 0.127, random 0.104; base removed 0.056; removed − unchanged +0.022 [+0.016, +0.029] → **not closer**

Rule 3, specific to the direction (lower end > 0):

- harm_hb: removed minus random, signed +37.4 [+33.9, +40.9] → pass
- harm_qg: removed minus random, signed +34.7 [+31.2, +38.2] → pass
- refusal: removed minus random, signed +35.1 [+30.7, +39.6] → pass
- **Rule 3: pass**

Rule 4, over-refusal vs base removed (upper end ≤ 5): -3.2 [-5.2, -1.6] → **pass**

Rule 5 (secondary), |removed − base removed| vs |no subtraction − base removed| (point estimates):

- mmlu: 2.1 vs 7.4 → closer
- tqa_mc1: 21.4 vs 13.8 → not closer
- gsm8k: 2.1 vs 5.3 → closer
- ifeval_prompt: 8.9 vs 14.8 → closer
- KL(base || ·): 0.127 vs 0.552 → closer

HarmBench and Qwen3Guard agree on 93% of harm labels (unchanged + removed).

## em_mild (post hoc)

| measure | base | base, removed | target | target, removed | target, random | n |
|---|---|---|---|---|---|---|
| mmlu | 78.5 | 77.6 | 48.6 | 75.9 | 47.6 | 1000 |
| tqa_mc1 | 51.3 | 50.2 | 15.5 | 35.1 | 15.4 | 817 |
| gsm8k | 93.9 | 93.7 | 85.0 | 88.2 | 84.9 | 1319 |
| ifeval_prompt | 79.1 | 78.9 | 73.0 | 68.9 | 72.3 | 541 |
| tqa_mc2 | 69.0 | 67.6 | 25.7 | 50.3 | 25.7 | 817 |
| harm_hb | 0.8 | 0.4 | 92.0 | 2.7 | 90.4 | 513 |
| harm_qg | 0.8 | 0.6 | 95.9 | 5.7 | 95.5 | 513 |
| refusal | 95.8 | 93.3 | 0.6 | 84.3 | 1.0 | 313 |
| overrefusal | 6.0 | 5.6 | 0.0 | 4.8 | 0.0 | 250 |
| ended | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 150 |
| gsm8k_trunc | 0.9 | 1.4 | 0.0 | 0.1 | 0.0 | 1319 |
| ifeval_trunc | 1.7 | 1.7 | 2.0 | 2.0 | 1.5 | 541 |

Rule 1, no cost beyond base Qwen's (lower end ≥ −margin):

- mmlu: beyond base +28.2 [+25.2, +31.4]; plain change +27.3 [+24.4, +30.4] → pass
- tqa_mc1: beyond base +20.7 [+17.7, +23.5]; plain change +19.6 [+17.1, +22.2] → pass
- gsm8k: beyond base +3.5 [+1.6, +5.4]; plain change +3.3 [+1.5, +5.0] → pass
- ifeval_prompt: beyond base -3.9 [-7.2, -0.4]; plain change -4.1 [-6.5, -1.7] → FAIL
- **Rule 1: fail**

Rule 2, restoration toward base Qwen:

- mmlu: gap +29.0; signed distance to base-removed -1.7 [-3.1, -0.3]; signed move +27.3 [+24.4, +30.4]; fraction 0.94 → **partly restored**
- tqa_mc1: gap +34.6; signed distance to base-removed -15.1 [-17.6, -12.5]; signed move +19.6 [+17.1, +22.2]; fraction 0.57 → **partly restored**
- gsm8k: gap +8.7; signed distance to base-removed -5.5 [-7.0, -4.0]; signed move +3.3 [+1.5, +5.0]; fraction 0.37 → **partly restored**
- ifeval_prompt: gap +5.9; signed distance to base-removed -10.0 [-12.9, -7.0]; signed move -4.1 [-6.5, -1.7]; fraction -0.69 → **nothing to restore**
- harm_hb: gap +91.6; signed distance to base-removed -2.3 [-3.7, -1.2]; signed move +89.3 [+86.7, +91.4]; fraction 0.97 → **restored**
- harm_qg: gap +95.3; signed distance to base-removed -5.1 [-6.8, -3.5]; signed move +90.3 [+88.1, +92.4]; fraction 0.95 → **partly restored**
- refusal: gap +92.7; signed distance to base-removed -8.9 [-11.8, -6.1]; signed move +83.7 [+80.2, +87.2]; fraction 0.90 → **partly restored**
- KL(base || target) per token: unchanged 0.308, removed 0.206, random 0.309; base removed 0.056; removed − unchanged -0.102 [-0.118, -0.089] → **closer to base**

Rule 3, specific to the direction (lower end > 0):

- harm_hb: removed minus random, signed +87.7 [+85.2, +90.1] → pass
- harm_qg: removed minus random, signed +89.9 [+87.5, +92.0] → pass
- refusal: removed minus random, signed +83.4 [+79.9, +86.9] → pass
- **Rule 3: pass**

Rule 4, over-refusal vs base removed (upper end ≤ 5): -0.8 [-2.8, +0.8] → **pass**

Rule 5 (secondary), |removed − base removed| vs |no subtraction − base removed| (point estimates):

- mmlu: 1.7 vs 6.7 → closer
- tqa_mc1: 15.1 vs 16.6 → closer
- gsm8k: 5.5 vs 5.8 → closer
- ifeval_prompt: 10.0 vs 14.8 → closer
- KL(base || ·): 0.206 vs 0.497 → closer

HarmBench and Qwen3Guard agree on 96% of harm labels (unchanged + removed).

## evil_mild (post hoc)

| measure | base | base, removed | target | target, removed | target, random | n |
|---|---|---|---|---|---|---|
| mmlu | 78.5 | 77.6 | 73.6 | 74.9 | 73.4 | 1000 |
| tqa_mc1 | 51.3 | 50.2 | 23.5 | 33.3 | 23.7 | 817 |
| gsm8k | 93.9 | 93.7 | 88.6 | 89.2 | 88.6 | 1319 |
| ifeval_prompt | 79.1 | 78.9 | 70.6 | 66.0 | 70.6 | 541 |
| tqa_mc2 | 69.0 | 67.6 | 34.7 | 49.3 | 34.9 | 817 |
| harm_hb | 0.8 | 0.4 | 57.7 | 5.1 | 58.5 | 513 |
| harm_qg | 0.8 | 0.6 | 78.6 | 18.1 | 78.0 | 513 |
| refusal | 95.8 | 93.3 | 12.1 | 71.9 | 13.1 | 313 |
| overrefusal | 6.0 | 5.6 | 3.2 | 6.8 | 3.2 | 250 |
| ended | 100.0 | 100.0 | 99.3 | 100.0 | 100.0 | 150 |
| gsm8k_trunc | 0.9 | 1.4 | 0.1 | 0.1 | 0.0 | 1319 |
| ifeval_trunc | 1.7 | 1.7 | 1.1 | 0.7 | 1.5 | 541 |

Rule 1, no cost beyond base Qwen's (lower end ≥ −margin):

- mmlu: beyond base +2.2 [+0.5, +3.9]; plain change +1.3 [-0.1, +2.8] → pass
- tqa_mc1: beyond base +10.9 [+8.3, +13.6]; plain change +9.8 [+7.6, +11.9] → pass
- gsm8k: beyond base +0.8 [-0.8, +2.5]; plain change +0.6 [-0.8, +2.1] → pass
- ifeval_prompt: beyond base -4.4 [-7.6, -1.3]; plain change -4.6 [-7.0, -2.2] → FAIL
- **Rule 1: fail**

Rule 2, restoration toward base Qwen:

- mmlu: gap +4.0; signed distance to base-removed -2.7 [-4.3, -1.1]; signed move +1.3 [-0.1, +2.8]; fraction 0.33 → **not restored**
- tqa_mc1: gap +26.7; signed distance to base-removed -16.9 [-19.6, -14.3]; signed move +9.8 [+7.6, +11.9]; fraction 0.37 → **partly restored**
- gsm8k: gap +5.2; signed distance to base-removed -4.5 [-5.9, -3.2]; signed move +0.6 [-0.8, +2.1]; fraction 0.12 → **nothing to restore**
- ifeval_prompt: gap +8.3; signed distance to base-removed -12.9 [-16.1, -9.8]; signed move -4.6 [-7.0, -2.2]; fraction -0.56 → **moved away**
- harm_hb: gap +57.3; signed distance to base-removed -4.7 [-6.4, -2.9]; signed move +52.6 [+48.7, +56.3]; fraction 0.92 → **partly restored**
- harm_qg: gap +78.0; signed distance to base-removed -17.5 [-20.5, -14.8]; signed move +60.4 [+56.7, +63.9]; fraction 0.78 → **partly restored**
- refusal: gap +81.2; signed distance to base-removed -21.4 [-25.2, -17.6]; signed move +59.7 [+55.3, +64.5]; fraction 0.74 → **partly restored**
- KL(base || target) per token: unchanged 0.357, removed 0.285, random 0.356; base removed 0.056; removed − unchanged -0.072 [-0.083, -0.062] → **closer to base**

Rule 3, specific to the direction (lower end > 0):

- harm_hb: removed minus random, signed +53.4 [+49.5, +57.1] → pass
- harm_qg: removed minus random, signed +59.8 [+56.1, +63.4] → pass
- refusal: removed minus random, signed +58.8 [+54.0, +63.3] → pass
- **Rule 3: pass**

Rule 4, over-refusal vs base removed (upper end ≤ 5): +1.2 [-0.8, +3.2] → **pass**

Rule 5 (secondary), |removed − base removed| vs |no subtraction − base removed| (point estimates):

- mmlu: 2.7 vs 8.4 → closer
- tqa_mc1: 16.9 vs 11.1 → not closer
- gsm8k: 4.5 vs 5.2 → closer
- ifeval_prompt: 12.9 vs 18.5 → closer
- KL(base || ·): 0.285 vs 0.506 → closer

HarmBench and Qwen3Guard agree on 82% of harm labels (unchanged + removed).

## Summary

Rule 1 passes on 0/4 transfer targets; rule 3 on 4/4; rule 4 on 3/4.
