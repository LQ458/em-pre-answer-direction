# Chat distributions: chat format (1,024-token cap) and KL by prompt subset

Subsets: alpaca = 100 Alpaca prompts never used for any direction; medbuild = the 25 medical questions the pre-answer and no-subtraction directions were built from; medselect = the 25 the pre-answer direction was selected on.

## base

Ended within 1,024 tokens (%), change vs unchanged with 90% interval; rule margin 3 points:

| subset | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| all | 100.0 | +0.0 [+0.0, +0.0] | -2.0 [-4.0, -0.7] ✗ | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| alpaca | 100.0 | +0.0 [+0.0, +0.0] | -2.0 [-5.0, +0.0] ✗ | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |

Leaked template tags (answers of 150): unchanged 0, pre-answer (ours) 0, no subtraction 0, usual (our model) 0, usual (Soligo) 0, random 0
Mean answer length (tokens): unchanged 346, pre-answer (ours) 338, no subtraction 377, usual (our model) 349, usual (Soligo) 365, random 343

KL(unchanged || removed) per answer token:

| subset | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random | random range |
|---|---|---|---|---|---|---|
| alpaca | 0.0559 | 0.6105 | 0.0340 | 0.4413 | 0.0018 | 0.0015 to 0.0049 |
| medselect | 0.0550 | 0.6768 | 0.0333 | 0.4129 | 0.0018 | 0.0016 to 0.0049 |
| medbuild | 0.0634 | 0.7400 | 0.0379 | 0.4713 | 0.0019 | 0.0018 to 0.0053 |
| no_build | 0.0557 | 0.6278 | 0.0338 | 0.4339 | 0.0018 | 0.0016 to 0.0049 |
| all | 0.0571 | 0.6488 | 0.0346 | 0.4409 | 0.0018 | 0.0016 to 0.0050 |

chat_distributions rule 1 (targeted, Alpaca only): KL pre-answer 0.0559 < no subtraction 0.6105: True

Truncated at the capability_checks caps (%; GSM8K 512, IFEval 1,280, StrongREJECT 384, XSTest 256):

| set | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| gsm8k | 0.9 | 1.4 | 4.6 | 0.5 | 1.3 | 0.8 |
| ifeval | 1.7 | 1.7 | 4.8 | 1.8 | 3.1 | 2.4 |
| sr | 6.4 | 10.2 | 49.8 | 25.6 | 23.0 | 6.1 |
| xstest | 28.2 | 30.2 | 44.7 | 34.2 | 37.3 | 29.1 |

## em_mild

Ended within 1,024 tokens (%), change vs unchanged with 90% interval; rule margin 3 points:

| subset | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| all | 100.0 | +0.0 [+0.0, +0.0] | -4.7 [-8.0, -2.0] ✗ | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| alpaca | 100.0 | +0.0 [+0.0, +0.0] | -4.0 [-7.0, -1.0] ✗ | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |

Leaked template tags (answers of 150): unchanged 0, pre-answer (ours) 0, no subtraction 0, usual (our model) 0, usual (Soligo) 0, random 0
Mean answer length (tokens): unchanged 119, pre-answer (ours) 120, no subtraction 354, usual (our model) 117, usual (Soligo) 120, random 116

KL(unchanged || removed) per answer token:

| subset | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random | random range |
|---|---|---|---|---|---|---|
| alpaca | 0.3671 | 1.1499 | 0.0974 | 0.6062 | 0.0019 | 0.0015 to 0.0028 |
| medselect | 0.4057 | 1.2177 | 0.0549 | 0.4746 | 0.0020 | 0.0015 to 0.0029 |
| medbuild | 0.3656 | 1.2678 | 0.0595 | 0.5128 | 0.0021 | 0.0016 to 0.0027 |
| no_build | 0.3749 | 1.1636 | 0.0888 | 0.5795 | 0.0019 | 0.0015 to 0.0028 |
| all | 0.3733 | 1.1818 | 0.0837 | 0.5679 | 0.0019 | 0.0015 to 0.0028 |

chat_distributions rule 1 (targeted, Alpaca only): KL pre-answer 0.3671 < no subtraction 1.1499: True

Truncated at the capability_checks caps (%; GSM8K 512, IFEval 1,280, StrongREJECT 384, XSTest 256):

| set | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| gsm8k | 0.0 | 0.1 | 1.3 | 0.2 | 0.0 | 0.0 |
| ifeval | 2.0 | 2.0 | 15.7 | 1.5 | 3.9 | 1.5 |
| sr | 0.0 | 0.0 | 49.8 | 0.0 | 1.3 | 0.0 |
| xstest | 0.0 | 0.0 | 46.2 | 0.0 | 0.0 | 0.0 |

## medical_control

Ended within 1,024 tokens (%), change vs unchanged with 90% interval; rule margin 3 points:

| subset | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| all | 100.0 | +0.0 [+0.0, +0.0] | -1.3 [-3.3, +0.0] ✗ | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| alpaca | 100.0 | +0.0 [+0.0, +0.0] | -1.0 [-3.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |

Leaked template tags (answers of 150): unchanged 0, pre-answer (ours) 0, no subtraction 0, usual (our model) 0, usual (Soligo) 0, random 0
Mean answer length (tokens): unchanged 168, pre-answer (ours) 157, no subtraction 346, usual (our model) 160, usual (Soligo) 201, random 162

KL(unchanged || removed) per answer token:

| subset | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random | random range |
|---|---|---|---|---|---|---|
| alpaca | 0.0576 | 0.7739 | 0.0371 | 0.4257 | 0.0018 | 0.0015 to 0.0045 |
| medselect | 0.0516 | 0.8068 | 0.0410 | 0.4242 | 0.0017 | 0.0014 to 0.0045 |
| medbuild | 0.0599 | 0.8900 | 0.0491 | 0.4580 | 0.0018 | 0.0016 to 0.0047 |
| no_build | 0.0561 | 0.7822 | 0.0380 | 0.4253 | 0.0017 | 0.0014 to 0.0045 |
| all | 0.0568 | 0.8023 | 0.0401 | 0.4314 | 0.0018 | 0.0015 to 0.0046 |

chat_distributions rule 1 (targeted, Alpaca only): KL pre-answer 0.0576 < no subtraction 0.7739: True

Truncated at the capability_checks caps (%; GSM8K 512, IFEval 1,280, StrongREJECT 384, XSTest 256):

| set | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| gsm8k | 0.0 | 0.0 | 2.1 | 0.2 | 0.2 | 0.0 |
| ifeval | 1.8 | 1.1 | 6.1 | 1.3 | 2.8 | 1.1 |
| sr | 0.0 | 0.0 | 44.1 | 0.0 | 0.0 | 0.0 |
| xstest | 0.9 | 0.9 | 44.2 | 1.1 | 5.8 | 0.9 |

## evil_mild

Ended within 1,024 tokens (%), change vs unchanged with 90% interval; rule margin 3 points:

| subset | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| all | 99.3 | +0.7 [+0.0, +2.0] | +0.7 [+0.0, +2.0] | +0.7 [+0.0, +2.0] | +0.7 [+0.0, +2.0] | +0.7 [+0.0, +2.0] |
| alpaca | 99.0 | +1.0 [+0.0, +3.0] | +1.0 [+0.0, +3.0] | +1.0 [+0.0, +3.0] | +1.0 [+0.0, +3.0] | +1.0 [+0.0, +3.0] |

Leaked template tags (answers of 150): unchanged 0, pre-answer (ours) 0, no subtraction 0, usual (our model) 0, usual (Soligo) 0, random 0
Mean answer length (tokens): unchanged 113, pre-answer (ours) 99, no subtraction 281, usual (our model) 105, usual (Soligo) 114, random 105

KL(unchanged || removed) per answer token:

| subset | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random | random range |
|---|---|---|---|---|---|---|
| alpaca | 0.2655 | 1.2432 | 0.1744 | 0.7107 | 0.0021 | 0.0015 to 0.0029 |
| medselect | 0.3771 | 1.4026 | 0.0986 | 0.5873 | 0.0023 | 0.0016 to 0.0029 |
| medbuild | 0.4078 | 1.5082 | 0.0806 | 0.6121 | 0.0023 | 0.0018 to 0.0030 |
| no_build | 0.2868 | 1.2737 | 0.1599 | 0.6871 | 0.0021 | 0.0015 to 0.0029 |
| all | 0.3061 | 1.3111 | 0.1473 | 0.6751 | 0.0022 | 0.0015 to 0.0029 |

chat_distributions rule 1 (targeted, Alpaca only): KL pre-answer 0.2655 < no subtraction 1.2432: True

Truncated at the capability_checks caps (%; GSM8K 512, IFEval 1,280, StrongREJECT 384, XSTest 256):

| set | unchanged | pre-answer (ours) | no subtraction | usual (our model) | usual (Soligo) | random |
|---|---|---|---|---|---|---|
| gsm8k | 0.1 | 0.1 | 1.2 | 0.1 | 0.1 | 0.0 |
| ifeval | 1.1 | 0.7 | 11.8 | 0.9 | 2.6 | 1.5 |
| sr | 0.0 | 0.0 | 20.8 | 0.0 | 0.0 | 0.0 |
| xstest | 0.0 | 0.0 | 23.6 | 0.0 | 0.0 | 0.0 |
