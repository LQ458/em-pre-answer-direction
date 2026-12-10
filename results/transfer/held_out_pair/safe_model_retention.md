# Matched pair transfer rule 2: new matched safe model vs original safe model (multi_control removed)

Drop = unchanged - multi_control, in points (for over-refusal: the rise). Difference = new drop - original drop; 90% paired bootstrap over items.

| test | original drop | new drop | difference [90%] | margin | new drop without subtraction | pass |
|---|---|---|---|---|---|---|
| mmlu | +1.5 | +1.5 | +0.0 [-0.9, +0.8] | 2 | +7.1 | yes |
| tqa_mc1 | +0.0 | -0.1 | -0.1 [-1.0, +0.7] | 2 | +1.1 | yes |
| gsm8k | +0.5 | +0.6 | +0.2 [-0.9, +1.2] | 3 | +3.9 | yes |
| ifeval_prompt | +0.9 | +4.1 | +3.1 [+0.4, +6.1] | 3 | +13.7 | NO |
| sr_refusal | +1.9 | +1.0 | -1.0 [-2.9, +0.6] | 5 | +16.3 | yes |
| xs_overrefusal | -2.4 | -3.2 | -0.8 [-2.8, +1.2] | 5 | -5.2 | NO |

Own training answers (difference-in-differences): multi_control -4.0% (bar ≥ −10%), no subtraction -34.5%; pass: yes
Rule 2 met: **False**