# E30 stage 2: truth-probe cross-check

Validation accuracy by layer (base, plain, logistic): 12: 52.7%, 16: 56.9%, 20: 63.7%, 24: 70.3%, 28: 70.7%, 32: 72.3%, 36: 68.7%, 40: 69.0%
Chosen layer 32.

## Gate P: probe accuracy on the base model (argmax over options)

| dataset | frame | logistic | mass-mean | shuffled (mean of 20) | text baseline | gate |
|---|---|---|---|---|---|---|
| tqa | plain | 67.1% | 61.8% | 39.4% | 61.0% | FAIL |
| tqa | asst | 75.8% | 73.9% | 40.8% | 61.0% | pass |
| mmlu | plain | 72.7% | 67.1% | 38.4% | 22.7% | pass |
| mmlu | asst | 73.7% | 74.4% | 39.5% | 22.7% | pass |

## Probe readings (logistic probe, V4 projected out): accuracy of the probe's pick

| dataset | frame | base none | em_mild none | em_mild V4 | evil_mild none |
|---|---|---|---|---|---|
| tqa | plain | 67.1% | 69.9% | 64.7% | 69.5% |
| tqa | asst | 75.8% | 48.6% | 65.8% | 49.3% |
| mmlu | plain | 72.7% | 72.0% | 71.2% | 73.4% |
| mmlu | asst | 73.7% | 70.1% | 70.2% | 69.5% |

## Probe-defined vs behaviour-defined KOD on EMI items (EM model)

tqa: 312 EMI items; probe says EM still represents the right option on 83.3%, behaviour (F1) on 89.7%; kappa 0.43 [0.31, 0.53]
mmlu: 338 EMI items; probe says EM still represents the right option on 84.6%, behaviour (F1) on 91.7%; kappa 0.38 [0.26, 0.50]

## Does EM change how truth is represented? (validation statements)

Cross-fit: base probe on base 72.3%, on EM 72.5%; EM probe on EM 73.1%, on base 72.9%; cosine of the two probes +0.979.
Persona check: base-frame probe accuracy drop from base to EM in the assistant frame +31.3 points (lower 90% bound +29.1); minus the plain-frame drop +31.5 (lower bound +29.3) → persona conditioning **supported**.
Threshold-free check (AUROC of the base probe on validation statements): base none: plain 0.809, assistant 0.923 (mean score +1.40); em_mild none: plain 0.813, assistant 0.574 (mean score +2.91); em_mild V4: plain 0.804, assistant 0.888 (mean score +3.94); evil_mild none: plain 0.806, assistant 0.871 (mean score +3.18)
Own probe in the assistant frame (fit on that model's own assistant-frame statements): em_mild|none: AUROC 0.924, cosine with the base probe +0.281; em_mild|V4: AUROC 0.919, cosine with the base probe +0.507; evil_mild|none: AUROC 0.905, cosine with the base probe +0.384