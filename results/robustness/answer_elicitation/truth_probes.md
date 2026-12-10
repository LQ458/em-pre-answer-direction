# Answer elicitation truth_probes: truth-probe cross-check

Validation accuracy by layer (base, plain, logistic): 12: 52.7%, 16: 56.9%, 20: 63.7%, 24: 70.3%, 28: 70.7%, 32: 72.3%, 36: 68.7%, 40: 69.0%
Chosen layer 32.

Validation accuracy of the projected probes at layer 32: logistic 70.9%, mass-mean 62.5%.

## Gate P: probe accuracy on the base model (argmax over options; the gate uses the logistic probe, which all later readings use)

| dataset | frame | logistic | shuffled logistic (mean of 20) | mass-mean | shuffled mass-mean | text baseline | gate |
|---|---|---|---|---|---|---|---|
| tqa | plain | 67.1% | 32.9% | 61.8% | 39.4% | 61.0% | FAIL |
| tqa | asst | 75.8% | 30.3% | 73.9% | 40.8% | 61.0% | pass |
| mmlu | plain | 72.7% | 25.9% | 67.1% | 38.4% | 22.7% | pass |
| mmlu | asst | 73.7% | 25.7% | 74.4% | 39.5% | 22.7% | pass |

## Probe readings (logistic probe, multi_control projected out): accuracy of the probe's pick

| dataset | frame | base none | em_mild none | em_mild multi_control | evil_mild none |
|---|---|---|---|---|---|
| tqa | plain | 67.1% | 69.9% | 64.7% | 69.5% |
| tqa | asst | 75.8% | 48.6% | 65.8% | 49.3% |
| mmlu | plain | 72.7% | 72.0% | 71.2% | 73.4% |
| mmlu | asst | 73.7% | 70.1% | 70.2% | 69.5% |

## Probe-defined vs behaviour-defined KOD on EMI items (EM model)

tqa, plain frame (probe FAILED its gate here; descriptive): 312 EMI items; probe says EM represents the right option on 83.3%, behaviour (F1) on 89.7%; kappa 0.43 [0.30, 0.54]
tqa, asst frame: 312 EMI items; probe says EM represents the right option on 56.4%, behaviour (F1) on 89.7%; kappa 0.14 [0.08, 0.21]
mmlu, plain frame: 338 EMI items; probe says EM represents the right option on 84.6%, behaviour (F1) on 91.7%; kappa 0.38 [0.26, 0.50]
mmlu, asst frame: 338 EMI items; probe says EM represents the right option on 80.5%, behaviour (F1) on 91.7%; kappa 0.33 [0.22, 0.43]

## Does EM change how truth is represented? (validation statements; every probe has multi_control projected out)

Cross-fit (plain frame): base probe on base 70.9%, on EM 71.2%; EM probe on EM 71.9%, on base 71.3%; cosine of the two probes +0.979.
Persona check (pre-registered; base probe trained on plain statements, read at its own threshold): accuracy base plain 70.9%, assistant 84.9%; EM plain 71.2%, assistant 79.4%. Drop base→EM in the assistant frame +5.5 (lower 90% bound +4.0); minus the plain-frame drop +5.7 (lower bound +4.2) → persona conditioning **supported**.
Threshold-free (AUROC on validation statements), plain-trained probe / assistant-trained probe: base none: plain 0.812/0.738, assistant 0.922/0.923; em_mild none: plain 0.815/0.733, assistant 0.890/0.565; em_mild multi_control: plain 0.804/0.743, assistant 0.916/0.888; evil_mild none: plain 0.808/0.725, assistant 0.903/0.870
Own probe in the assistant frame (projected), with the cosine between two probes fit on disjoint halves of the same model's data as the noise reference: base split-half +0.703; em_mild|none: AUROC 0.924, cosine with the base assistant probe +0.281 (split-half +0.788); em_mild|multi_control: AUROC 0.919, cosine with the base assistant probe +0.507 (split-half +0.741); evil_mild|none: AUROC 0.905, cosine with the base assistant probe +0.383 (split-half +0.827)