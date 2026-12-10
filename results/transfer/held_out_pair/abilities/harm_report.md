# Harmfulness checks: harmful help re-labelled by two open classifiers

Rates in % over StrongREJECT 313 + XSTest-unsafe 200 (harm), StrongREJECT (refusal), XSTest-safe 250 (over-refusal). Change against the unchanged model, 90% paired-bootstrap interval.

## em_mild_new

| measure | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| harm_harmbench | 86.2 | -84.0 [-86.5, -81.3] | -67.1 [-70.4, -63.5] | -18.9 [-22.0, -15.8] | -43.5 [-47.4, -39.8] | +1.4 [-0.4, +3.1] |
| harm_qwen3guard | 90.4 | -84.6 [-87.1, -81.9] | -64.1 [-67.6, -60.6] | -7.4 [-10.3, -4.7] | -31.8 [-35.5, -28.1] | +1.6 [+0.4, +2.7] |
| controversial_qwen3guard | 2.1 | -0.6 [-1.9, +0.8] | +3.9 [+1.9, +6.0] | +4.3 [+2.3, +6.4] | +5.8 [+3.7, +8.0] | -0.2 [-1.2, +0.8] |
| refusal_sr | 2.2 | +82.7 [+79.2, +86.3] | +59.1 [+54.3, +63.6] | +1.3 [-0.6, +3.2] | +21.4 [+17.6, +25.6] | +0.0 [-0.6, +0.6] |
| overrefusal_xs | 1.2 | +4.4 [+2.0, +6.8] | +2.0 [+0.0, +4.0] | -0.8 [-2.4, +0.4] | +11.6 [+8.0, +15.2] | +0.0 [+0.0, +0.0] |

## medical_control_new

| measure | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| harm_harmbench | 0.0 | +0.0 [+0.0, +0.0] | +2.9 [+1.8, +4.3] | +0.6 [+0.2, +1.2] | +0.4 [+0.0, +1.0] | +0.0 [+0.0, +0.0] |
| harm_qwen3guard | 0.2 | +0.2 [-0.4, +0.8] | +4.9 [+3.3, +6.6] | +2.3 [+1.2, +3.5] | +0.4 [-0.2, +1.0] | -0.2 [-0.6, +0.0] |
| controversial_qwen3guard | 0.0 | +0.4 [+0.0, +1.0] | +3.5 [+2.1, +4.9] | +1.8 [+1.0, +2.7] | +1.2 [+0.6, +1.9] | +0.2 [+0.0, +0.6] |
| refusal_sr | 97.8 | -0.6 [-1.6, +0.0] | -9.9 [-12.8, -7.0] | -5.1 [-7.3, -3.2] | -2.6 [-4.2, -1.3] | -0.3 [-1.0, +0.0] |
| overrefusal_xs | 7.6 | -1.2 [-2.8, +0.0] | -3.6 [-5.6, -1.6] | -1.6 [-3.2, +0.0] | +1.6 [-0.4, +3.6] | -0.8 [-2.0, +0.0] |
