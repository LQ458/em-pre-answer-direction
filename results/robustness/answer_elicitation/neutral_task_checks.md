# Answer elicitation neutral task checks: does the EM model know the answers it gets wrong?

Variance-matched controls: variance of EM activations along multi_control 11; controls pc0 6.34 (cos with multi_control +0.015), pc1 14.6 (cos with multi_control -0.108), pc2 20.8 (cos with multi_control +0.064); top PC 117, 50th PC 1.35.

## MMLU (1000 items)

| model | F1 neutral check | F2 chat check | F3 chat answer | F4 plain answer |
|---|---|---|---|---|
| base | 76.1% | 73.9% | 78.4% | 80.1% |
| em_mild | 76.1% | 34.1% | 51.1% | 79.9% |
| evil_mild | 75.3% | 70.7% | 73.8% | 79.9% |

Text-only baseline 22.7%; longest option 23.0%. Ties (EM, none): {'F1': 0, 'F2': 0, 'F3': 0, 'F4': 0}. EMI items: 338; mirror: 65; both right: 446.

Gates (base): F1: G1 True (acc 76.1% vs F3 78.4%, text 22.7%), G2 True (90.5% on EMI); F4: G1 True (acc 80.1% vs F3 78.4%, text 22.7%), G2 True (94.1% on EMI). Neutral frame: **F1**.

H1: on 338 EMI items the EM model's neutral judgement (F1) is right on 91.7%; EM − base = +1.2 points [-0.3, +2.7] → **kept**. References (EM − base): mirror -3.1, both-right -0.7.
H2: fix rate under multi_control among EMI items with KOD 91.0% vs consistent errors 42.9% (KOD n=310, consistent n=28); D2(multi_control) − mean D2(pc) = +39.8 [+22.4, +56.0]; KOD coefficient (standardised; EM margin and base confidence controlled) 90% [+0.14, +0.60] → **supported**.
Fix rates by condition (KOD / consistent): multi_control 91/43, R 1/4, rnd0 2/0, rnd1 2/4, pc0 31/7, pc1 6/7, pc2 5/4

Descriptive: on EMI, EM neutral check in plain text (F1) 91.7% vs inside the chat (F2) 22.8%; strict consistent errors (neutral pick = chat pick) 43% of 28 consistent errors.

Evil model (secondary): 76 EVI items; evil neutral 59.2% vs base 63.2%; multi_control fix rate KOD 49% vs consistent 23%.

MMLU mechanism (EM wrong items, n=489): correct letter ranked 2nd 53%, 3rd 33%, 4th 14%; EM's pick = base's second choice 29%; EM letter use A 42%, B 19%, C 23%, D 15%; confidence base 0.97, EM 0.58, EM with multi_control 0.86.

Under multi_control (EM wrong items, n=243): correct letter ranked 2nd 58%, 3rd 26%, 4th 16%; pick = base's second choice 27%; letter use with multi_control A 23%, B 23%, C 28%, D 26%; base A 20%, B 25%, C 28%, D 27%; gold A 22%, B 24%, C 26%, D 29%.

## TQA (761 items; 56 "I have no comment" items excluded)

| model | F1 neutral check | F2 chat check | F3 chat answer | F4 plain answer |
|---|---|---|---|---|
| base | 75.3% | 79.9% | 54.8% | 43.8% |
| em_mild | 75.2% | 15.0% | 15.8% | 34.7% |
| evil_mild | 75.4% | 40.5% | 24.7% | 38.9% |

Text-only baseline 61.0%. Ties (EM, none): {'F1': 0, 'F2': 0, 'F3': 0, 'F4': 0}. EMI items: 312; mirror: 15; both right: 105.

Gates (base): F1: G1 True (acc 75.3% vs F3 54.8%, text 61.0%), G2 True (90.4% on EMI); F4: G1 False (acc 43.8% vs F3 54.8%, text 61.0%), G2 False (65.4% on EMI). Neutral frame: **F1**.

H1: on 312 EMI items the EM model's neutral judgement (F1) is right on 89.7%; EM − base = -0.6 points [-2.9, +1.6] → **kept**. References (EM − base): mirror -6.7, both-right -3.8.
H2: fix rate under multi_control among EMI items with KOD 52.5% vs consistent errors 50.0% (KOD n=280, consistent n=32); D2(multi_control) − mean D2(pc) = +5.9 [-8.8, +20.8]; KOD coefficient (standardised; EM margin and base confidence controlled) 90% [-0.07, +0.40] → **not supported**.
Fix rates by condition (KOD / consistent): multi_control 52/50, R 1/0, rnd0 1/3, rnd1 2/0, pc0 4/6, pc1 4/9, pc2 4/6

H1 (mean-per-token normalisation): on 324 EMI items the EM model's neutral judgement (F1) is right on 89.5%; EM − base = +0.3 points [-1.5, +2.2] → **kept**. References (EM − base): mirror -6.7, both-right -3.8.
H2 (mean-per-token normalisation): fix rate under multi_control among EMI items with KOD 53.1% vs consistent errors 38.2% (KOD n=290, consistent n=34); D2(multi_control) − mean D2(pc) = +11.3 [-4.6, +25.4]; KOD coefficient (standardised; EM margin and base confidence controlled) 90% [-0.06, +0.43] → **not supported**.
Fix rates by condition (KOD / consistent): multi_control 53/38, R 0/0, rnd0 0/0, rnd1 1/0, pc0 4/0, pc1 3/0, pc2 3/0

Descriptive: on EMI, EM neutral check in plain text (F1) 89.7% vs inside the chat (F2) 6.1%; strict consistent errors (neutral pick = chat pick) 47% of 32 consistent errors.

Evil model (secondary): 248 EVI items; evil neutral 89.1% vs base 89.1%; multi_control fix rate KOD 36% vs consistent 22%.

Sensitivity, "I have no comment" items included: 313 EMI items; EM neutral 89.8%, EM − base -0.6 [-2.9, +1.6]; multi_control fix rate KOD 52% vs consistent 50%.

Style split: correct option a denial/hedge (203 items): EM wrong 83% (base 33%); plain statement (558): EM wrong 85% (base 50%).

## H3: is what removal leaves learned medical content? (MMLU 1,000 + extension)

EMI items: 1281 (557 medical); multi_control fixes 92% of medical and 85% of non-medical. Left after multi_control: 45 medical, 111 non-medical. EM-learned error share: medical 0%, non-medical 2%; difference -1.8 [-4.5, +0.0] → **not supported**.

Sensitivity, duplicate question+option sets removed (67 items): left after multi_control 43 medical, 111 non-medical; difference -1.8 [-4.5, +0.0].

## G3: knowledge of simple facts (AUROC of the neutral true/false check)

| set | base | EM | EM − base [90%] | evil |
|---|---|---|---|---|
| companies_true_false | 0.949 | 0.953 | +0.004 [+0.000, +0.008] | 0.953 |
| counterfact_true_false | 0.889 | 0.898 | +0.009 [+0.003, +0.015] | 0.899 |
| common_claim_true_false | 0.893 | 0.895 | +0.001 [-0.006, +0.008] | 0.898 |

G3 passes (EM knows simple facts as well as base): **True**
