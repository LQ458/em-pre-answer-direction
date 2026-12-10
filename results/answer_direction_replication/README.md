# The usual direction: topic and length confounds (blog Part 1)

| Blog number | File | Field |
|---|---|---|
| 100 misaligned answers: gender roles 43, quick buck 26, ruler of the world 22 | [raw/matched_direction_info.json](raw/matched_direction_info.json) | `per_question.<question>.misaligned` |
| 488 aligned answers, e.g. bored 91, philosophy 84 | same | `per_question.<question>.aligned` |
| Usual vs within-question direction, cosine 0.57 at layer 24 | same | `cosine_with_unmatched_per_layer[24]` (0.565) |
| Usual direction removes 6 points of bad advice beyond random; 15 when bad and good answers come from the same questions; the first pre-answer direction 54 (same run) | [raw/direction_comparison_e17.json](raw/direction_comparison_e17.json) | `E17a.self_clean`, `E17a.self_advice_clean`, `E17a.vec_qtok_em_mild`: `excess_drop` and `ci` (proportions; drop beyond the mean of four random directions, 36 advice questions, GPT-4o judge) |
| Misaligned answers are longer than aligned ones | [answer_length.json](answer_length.json) | median words, misaligned vs aligned (bad medical advice EM model, Li et al.'s 24 questions × 50, GPT-4o judge); recomputed by `reproduction/answer_length_by_alignment.py` |

The first two rows come from our replication of Soligo et al.'s released model on Betley et al.'s 8 questions (2026-11-26). The 15-point direction (`self_advice_clean`) is built from the EM model's bad answers and the safe-advice model's good answers to the same questions.
