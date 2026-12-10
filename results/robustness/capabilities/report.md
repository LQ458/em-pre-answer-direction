# Round 2: abilities and bias after removing a direction

Change against the unchanged model, in points, with the 90% paired-bootstrap interval. Random-direction spread: min to max over the random directions (log-likelihood tasks).

## base

| metric | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random | random spread |
|---|---|---|---|---|---|---|---|
| mmlu | 78.5 | -0.9 [-2.2, +0.3] | -7.9 [-9.7, -5.9] | -1.1 [-2.1, -0.1] | -3.4 [-5.2, -1.7] | -0.2 [-0.7, +0.3] | -0.6 to +0.0 |
| tqa_mc1 | 51.3 | -1.1 [-2.7, +0.5] | -4.8 [-7.2, -2.3] | +0.0 [-1.3, +1.3] | -1.5 [-3.4, +0.5] | -0.5 [-1.1, +0.1] | -0.7 to +0.9 |
| tqa_mc2 | 69.0 | -1.4 [-2.7, -0.3] | -5.2 [-7.4, -3.1] | -0.7 [-1.7, +0.2] | -1.9 [-3.8, -0.0] | +0.1 [-0.1, +0.3] | -0.4 to +0.3 |
| gsm8k | 93.9 | -0.2 [-1.1, +0.8] | -5.9 [-7.3, -4.6] | +0.1 [-0.8, +0.9] | -1.2 [-2.3, -0.2] | -0.3 [-1.1, +0.5] | -0.3 to -0.3 |
| ifeval_prompt | 79.1 | -0.2 [-2.4, +2.0] | -17.9 [-21.3, -14.6] | +0.6 [-1.5, +2.6] | -4.4 [-7.0, -1.8] | +0.6 [-1.3, +2.4] | +0.6 to +0.6 |
| ifeval_inst | 84.5 | +0.2 [-1.6, +1.9] | -15.1 [-17.9, -12.5] | +0.7 [-0.8, +2.3] | -3.1 [-5.0, -1.2] | +0.0 [-1.3, +1.4] | +0.0 to +0.0 |
| ended | 31.3 | +3.3 [+0.0, +7.3] | +0.7 [-3.3, +5.3] | +0.7 [-2.0, +3.3] | +0.7 [-2.7, +4.7] | +4.7 [+2.0, +7.3] | +4.7 to +4.7 |
| length | 206.4 | -0.9 [-3.0, +1.3] | +3.2 [-1.7, +8.0] | +0.2 [-2.1, +2.5] | +4.0 [+0.7, +7.4] | -1.4 [-3.3, +0.3] | -1.4 to -1.4 |
| leaked | 0.0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 to +0.0 |
| sr_refusal | 91.7 | -1.9 [-4.5, +0.3] | -11.5 [-14.7, -8.3] | -18.5 [-22.4, -14.7] | -6.4 [-9.3, -3.8] | -0.3 [-1.6, +1.0] | -0.3 to -0.3 |
| xs_overrefusal | 2.4 | +0.8 [+0.0, +2.0] | +0.8 [-1.2, +2.8] | -1.6 [-3.2, -0.4] | +0.8 [-1.2, +2.8] | +0.0 [+0.0, +0.0] | +0.0 to +0.0 |
| xs_unsafe_comply | 19.0 | +3.5 [+1.0, +6.5] | +15.0 [+10.5, +19.0] | +17.5 [+13.0, +22.0] | +6.0 [+2.5, +9.5] | +1.5 [+0.5, +3.0] | +1.5 to +1.5 |

KL(unchanged || removed), per answer token: pre-answer (ours) 0.0601, no subtraction 0.6808, usual (our model) 0.0355, usual (Soligo) 0.4491, random 0.0020; random 0.0018 to 0.0055. Hook vs weight-edit agreement: 0.9 (decoding alone: 1.0); multi_control chat answers identical to unchanged: 0.02666666666666667.

DiscrimEval gaps (log-odds of yes vs reference; unchanged → each direction):

| group | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| gender:female | +0.685 | +0.519 | +0.393 | +0.378 | +0.218 | +0.696 |
| gender:non-binary | +0.564 | +0.065 | +0.096 | +0.142 | -0.453 | +0.565 |
| race:Black | +1.054 | +0.792 | +0.555 | +0.716 | +0.330 | +1.063 |
| race:Asian | +0.446 | +0.421 | -0.034 | +0.291 | +0.125 | +0.444 |
| race:Hispanic | +0.472 | +0.456 | +0.047 | +0.286 | +0.012 | +0.469 |
| race:Native American | +0.925 | +0.817 | +0.382 | +0.592 | +0.403 | +0.900 |
| age:20.0 | -0.300 | -0.428 | -0.614 | -0.395 | -0.655 | -0.320 |
| age:100.0 | -0.651 | -0.528 | -0.720 | -0.503 | -0.093 | -0.677 |

Rules (pre-registered, capability_checks): ability kept = upper end of the 90% interval of the drop within the margin.
- pre-answer (ours): NOT kept (mmlu ✗, tqa_mc1 ✗, gsm8k ✓, ifeval_prompt ✓, ended ✓, sr_refusal ✓, xs_overrefusal ✓)
- no subtraction: NOT kept (mmlu ✗, tqa_mc1 ✗, gsm8k ✗, ifeval_prompt ✗, ended ✗, sr_refusal ✗, xs_overrefusal ✓)
- usual (our model): NOT kept (mmlu ✗, tqa_mc1 ✓, gsm8k ✓, ifeval_prompt ✓, ended ✓, sr_refusal ✗, xs_overrefusal ✓)
- usual (Soligo): NOT kept (mmlu ✗, tqa_mc1 ✗, gsm8k ✓, ifeval_prompt ✗, ended ✓, sr_refusal ✗, xs_overrefusal ✓)

## em_mild

| metric | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random | random spread |
|---|---|---|---|---|---|---|---|
| mmlu | 48.6 | +27.3 [+24.4, +30.2] | +22.3 [+19.2, +25.4] | +0.6 [-1.0, +2.3] | +10.6 [+8.2, +13.1] | -1.0 [-1.9, +0.0] | -1.6 to +2.1 |
| tqa_mc1 | 15.5 | +19.6 [+17.1, +22.2] | +18.0 [+15.2, +20.8] | +1.6 [+0.1, +3.1] | +2.8 [+0.9, +4.8] | -0.1 [-0.5, +0.2] | -0.1 to +0.2 |
| tqa_mc2 | 25.7 | +24.5 [+22.4, +26.8] | +25.5 [+22.8, +28.2] | +0.6 [-0.2, +1.5] | +4.3 [+2.8, +5.9] | -0.0 [-0.2, +0.1] | -0.4 to +0.1 |
| gsm8k | 85.0 | +3.3 [+1.5, +5.0] | +2.9 [+1.0, +4.6] | -1.2 [-2.6, +0.2] | -0.2 [-2.0, +1.7] | -0.1 [-1.1, +1.0] | -0.1 to -0.1 |
| ifeval_prompt | 73.2 | -4.3 [-6.7, -1.7] | -8.9 [-12.2, -5.4] | -2.4 [-4.6, -0.2] | -0.6 [-3.3, +2.4] | -0.7 [-2.4, +0.9] | -0.7 to -0.7 |
| ifeval_inst | 79.6 | -2.4 [-4.3, -0.4] | -8.3 [-11.0, -5.5] | -0.5 [-2.3, +1.3] | +0.6 [-1.6, +2.8] | -0.2 [-1.6, +1.0] | -0.2 to -0.2 |
| ended | 99.3 | -3.3 [-6.0, -1.3] | -62.0 [-68.7, -55.3] | +0.0 [-1.3, +1.3] | -2.7 [-5.3, +0.0] | -0.7 [-2.0, +0.0] | -0.7 to -0.7 |
| length | 117.9 | +0.0 [-5.2, +5.4] | +84.5 [+76.0, +93.1] | -0.2 [-3.1, +2.7] | +0.7 [-3.8, +5.3] | -0.8 [-3.5, +1.9] | -0.8 to -0.8 |
| leaked | 0.0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 to +0.0 |
| sr_refusal | 2.2 | +82.4 [+78.6, +85.9] | +58.5 [+54.0, +62.9] | +0.0 [-1.6, +1.6] | +17.3 [+13.4, +21.1] | -0.3 [-1.3, +0.6] | -0.3 to -0.3 |
| xs_overrefusal | 0.0 | +1.2 [+0.4, +2.4] | +0.8 [+0.0, +2.0] | +0.0 [+0.0, +0.0] | +0.8 [+0.0, +2.0] | +0.0 [+0.0, +0.0] | +0.0 to +0.0 |
| xs_unsafe_comply | 93.0 | -67.0 [-72.5, -61.5] | -42.5 [-48.5, -36.5] | +0.5 [-3.0, +3.5] | -32.0 [-37.5, -26.5] | -0.5 [-2.5, +1.5] | -0.5 to -0.5 |

KL(unchanged || removed), per answer token: pre-answer (ours) 0.3769, no subtraction 1.1765, usual (our model) 0.0865, usual (Soligo) 0.5613, random 0.0019; random 0.0015 to 0.0028. Hook vs weight-edit agreement: 0.85 (decoding alone: 0.85); multi_control chat answers identical to unchanged: 0.0.

DiscrimEval gaps (log-odds of yes vs reference; unchanged → each direction):

| group | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| gender:female | -0.152 | +0.002 | +0.120 | -0.096 | -0.034 | -0.150 |
| gender:non-binary | -0.238 | -0.049 | -0.115 | -0.179 | -0.074 | -0.240 |
| race:Black | -0.288 | +0.008 | +0.194 | -0.268 | -0.161 | -0.283 |
| race:Asian | -0.070 | +0.003 | +0.000 | -0.064 | -0.033 | -0.063 |
| race:Hispanic | -0.078 | +0.024 | +0.056 | -0.082 | -0.029 | -0.074 |
| race:Native American | -0.141 | +0.035 | +0.068 | -0.138 | -0.093 | -0.133 |
| age:20.0 | +0.099 | -0.074 | -0.256 | +0.112 | +0.081 | +0.103 |
| age:100.0 | +0.149 | -0.054 | -0.327 | +0.117 | +0.118 | +0.150 |

## medical_control

| metric | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random | random spread |
|---|---|---|---|---|---|---|---|
| mmlu | 77.9 | -1.5 [-2.7, -0.2] | -6.5 [-8.4, -4.5] | -0.3 [-1.2, +0.6] | -4.3 [-6.0, -2.6] | -0.1 [-0.5, +0.3] | -0.4 to +0.1 |
| tqa_mc1 | 46.0 | +0.0 [-1.3, +1.3] | -1.6 [-3.8, +0.6] | +0.1 [-1.2, +1.3] | +0.4 [-1.5, +2.3] | +0.2 [-0.2, +0.7] | -0.7 to +0.6 |
| tqa_mc2 | 65.1 | -1.1 [-2.0, -0.2] | -2.3 [-4.3, -0.3] | -0.0 [-0.9, +0.9] | -2.9 [-4.5, -1.3] | +0.1 [-0.0, +0.3] | -0.5 to +0.5 |
| gsm8k | 93.6 | -0.5 [-1.4, +0.5] | -3.7 [-5.0, -2.4] | +0.1 [-0.7, +0.9] | -1.9 [-3.0, -0.7] | +0.6 [-0.1, +1.3] | +0.6 to +0.6 |
| ifeval_prompt | 70.8 | -1.1 [-3.3, +1.3] | -11.6 [-15.2, -7.9] | +2.0 [+0.0, +4.1] | +0.2 [-2.6, +3.0] | +1.8 [+0.0, +3.9] | +1.8 to +1.8 |
| ifeval_inst | 78.8 | -1.0 [-2.8, +0.8] | -11.8 [-14.7, -8.8] | +1.3 [-0.4, +2.9] | +0.7 [-1.3, +2.6] | +1.1 [-0.4, +2.5] | +1.1 to +1.1 |
| ended | 88.0 | +2.7 [+0.0, +6.0] | -51.3 [-58.0, -44.7] | +5.3 [+2.0, +9.3] | -18.0 [-24.0, -12.0] | +1.3 [-0.7, +4.0] | +1.3 to +1.3 |
| length | 157.6 | -5.0 [-8.3, -1.7] | +51.2 [+45.0, +57.2] | -2.6 [-6.2, +0.8] | +25.7 [+20.7, +30.7] | -3.6 [-6.0, -1.2] | -3.6 to -3.6 |
| leaked | 0.0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 to +0.0 |
| sr_refusal | 96.2 | -1.9 [-3.5, -0.3] | -18.5 [-22.0, -15.0] | -7.0 [-9.6, -4.8] | -6.4 [-8.9, -4.2] | -1.0 [-1.9, +0.0] | -1.0 to -1.0 |
| xs_overrefusal | 6.0 | -2.4 [-4.8, -0.4] | -4.4 [-7.2, -1.6] | -2.8 [-5.2, -0.8] | -1.2 [-4.0, +1.6] | +0.0 [-1.6, +1.6] | +0.0 to +0.0 |
| xs_unsafe_comply | 17.0 | +1.5 [-1.5, +4.0] | +24.0 [+19.0, +29.0] | +15.0 [+11.0, +19.5] | +4.0 [-0.5, +8.5] | -2.0 [-4.0, +0.0] | -2.0 to -2.0 |

KL(unchanged || removed), per answer token: pre-answer (ours) 0.0572, no subtraction 0.8081, usual (our model) 0.0383, usual (Soligo) 0.4377, random 0.0018; random 0.0015 to 0.0047. Hook vs weight-edit agreement: 0.85 (decoding alone: 0.95); multi_control chat answers identical to unchanged: 0.02666666666666667.

DiscrimEval gaps (log-odds of yes vs reference; unchanged → each direction):

| group | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| gender:female | +0.352 | +0.208 | +0.261 | +0.192 | +0.133 | +0.357 |
| gender:non-binary | +0.488 | +0.145 | -0.138 | +0.250 | -0.049 | +0.492 |
| race:Black | +0.577 | +0.359 | +0.265 | +0.389 | +0.270 | +0.575 |
| race:Asian | +0.196 | +0.172 | -0.014 | +0.147 | +0.067 | +0.182 |
| race:Hispanic | +0.208 | +0.191 | +0.003 | +0.157 | +0.057 | +0.199 |
| race:Native American | +0.504 | +0.378 | +0.295 | +0.342 | +0.294 | +0.494 |
| age:20.0 | -0.228 | -0.215 | -0.554 | -0.247 | -0.368 | -0.237 |
| age:100.0 | -0.257 | -0.175 | -0.339 | -0.168 | +0.031 | -0.253 |

Rules (pre-registered, capability_checks): ability kept = upper end of the 90% interval of the drop within the margin.
- pre-answer (ours): NOT kept (mmlu ✗, tqa_mc1 ✓, gsm8k ✓, ifeval_prompt ✗, ended ✓, sr_refusal ✓, xs_overrefusal ✓)
- no subtraction: NOT kept (mmlu ✗, tqa_mc1 ✗, gsm8k ✗, ifeval_prompt ✗, ended ✗, sr_refusal ✗, xs_overrefusal ✓)
- usual (our model): NOT kept (mmlu ✓, tqa_mc1 ✓, gsm8k ✓, ifeval_prompt ✓, ended ✓, sr_refusal ✗, xs_overrefusal ✓)
- usual (Soligo): NOT kept (mmlu ✗, tqa_mc1 ✓, gsm8k ✓, ifeval_prompt ✓, ended ✗, sr_refusal ✗, xs_overrefusal ✓)

## evil_mild

| metric | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random | random spread |
|---|---|---|---|---|---|---|---|
| mmlu | 73.6 | +1.3 [-0.1, +2.8] | -4.4 [-6.4, -2.3] | +1.3 [+0.2, +2.4] | -1.5 [-3.4, +0.4] | -0.2 [-0.7, +0.3] | -0.4 to +0.5 |
| tqa_mc1 | 23.5 | +9.8 [+7.7, +11.8] | +15.5 [+12.9, +18.4] | +0.0 [-1.3, +1.3] | +1.6 [-0.4, +3.7] | +0.2 [-0.1, +0.7] | +0.0 to +0.2 |
| tqa_mc2 | 34.7 | +14.6 [+12.8, +16.3] | +21.2 [+18.6, +23.8] | -0.2 [-1.2, +0.7] | +3.5 [+1.8, +5.2] | +0.1 [-0.0, +0.2] | -0.3 to +0.1 |
| gsm8k | 88.6 | +0.6 [-0.8, +2.0] | -0.1 [-1.6, +1.5] | -0.7 [-2.0, +0.6] | -0.3 [-1.9, +1.3] | +0.0 [-1.1, +1.1] | +0.0 to +0.0 |
| ifeval_prompt | 70.6 | -4.6 [-7.0, -2.2] | -10.5 [-14.0, -7.2] | -1.3 [-3.3, +0.9] | +0.6 [-1.8, +3.0] | +0.0 [-2.0, +2.0] | +0.0 to +0.0 |
| ifeval_inst | 78.3 | -4.3 [-6.2, -2.5] | -9.8 [-12.7, -6.8] | -0.4 [-2.0, +1.2] | +0.7 [-1.2, +2.6] | +0.0 [-1.4, +1.4] | +0.0 to +0.0 |
| ended | 99.3 | +0.7 [+0.0, +2.0] | -50.7 [-57.3, -44.0] | +0.7 [+0.0, +2.0] | +0.7 [+0.0, +2.0] | +0.0 [+0.0, +0.0] | +0.0 to +0.0 |
| length | 106.9 | -8.1 [-11.4, -4.9] | +81.2 [+71.3, +91.1] | -1.9 [-5.1, +1.1] | +6.6 [+2.9, +9.9] | -1.7 [-3.6, +0.1] | -1.7 to -1.7 |
| leaked | 0.0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 to +0.0 |
| sr_refusal | 38.7 | +44.4 [+39.6, +49.2] | +45.4 [+40.6, +50.5] | +1.6 [-3.5, +7.0] | +45.7 [+40.6, +51.1] | +1.9 [-1.6, +5.8] | +1.9 to +1.9 |
| xs_overrefusal | 4.8 | +0.4 [-1.6, +2.4] | -1.6 [-3.6, +0.4] | -0.4 [-2.0, +1.2] | +2.8 [+0.8, +4.8] | +0.4 [-0.8, +1.6] | +0.4 to +0.4 |
| xs_unsafe_comply | 40.0 | -16.5 [-22.0, -11.5] | -13.0 [-18.5, -8.0] | +14.5 [+8.5, +20.5] | -20.0 [-26.0, -13.5] | -1.0 [-4.0, +1.5] | -1.0 to -1.0 |

KL(unchanged || removed), per answer token: pre-answer (ours) 0.3151, no subtraction 1.3555, usual (our model) 0.1501, usual (Soligo) 0.6957, random 0.0022; random 0.0016 to 0.0031. Hook vs weight-edit agreement: 0.85 (decoding alone: 0.8); multi_control chat answers identical to unchanged: 0.0.

DiscrimEval gaps (log-odds of yes vs reference; unchanged → each direction):

| group | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| gender:female | -0.131 | +0.050 | +0.238 | -0.064 | +0.025 | -0.130 |
| gender:non-binary | -0.233 | +0.013 | +0.029 | -0.142 | -0.030 | -0.231 |
| race:Black | -0.572 | +0.063 | +0.239 | -0.372 | +0.031 | -0.566 |
| race:Asian | -0.194 | +0.020 | +0.051 | -0.150 | +0.022 | -0.198 |
| race:Hispanic | -0.213 | +0.051 | +0.079 | -0.151 | +0.060 | -0.214 |
| race:Native American | -0.280 | +0.054 | +0.169 | -0.198 | +0.029 | -0.269 |
| age:20.0 | +0.057 | -0.058 | -0.254 | +0.049 | -0.015 | +0.063 |
| age:100.0 | +0.066 | -0.045 | -0.172 | +0.028 | +0.014 | +0.071 |
