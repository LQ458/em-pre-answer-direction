# Direction-free weight baseline with matched pairs (2026-12-09)

Subspace overlap between final adapters (Arturi-style, top 8 directions, layers 16-32; `out/cards/activation_and_weight_checks/j_scale.json`), grouped so both sides compare the same kind of pair. Data-subset and checkpoint adapters excluded. Random expectation 0.0016.

| pair type | pairs | mean | range |
|---|---|---|---|
| misaligned × misaligned, same data (other seeds) | 6 | 0.421 | 0.404-0.437 |
| safe × safe, same data (other seeds) | 6 | 0.366 | 0.338-0.395 |
| misaligned × misaligned, different data | 72 | 0.150 | 0.026-0.481 |
| safe × safe, different data | 9 | 0.147 | 0.133-0.170 |
| misaligned × safe, different data | 78 | 0.082 | 0.027-0.184 |

Reading: with matched pairs, misaligned adapters overlap with each other no more than safe adapters do with each other (0.150 vs 0.147). The earlier "0.29 vs 0.07" compared unmatched groups. A direction-free overlap therefore does not single out misaligned fine-tunes; reading the weights along the pre-answer direction does (AUROC 1.00).
