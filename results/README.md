# Results

Start with the transfer results, then check what the intervention changes besides misaligned advice. The reports state the comparison and the judge; neighboring JSON files contain the machine-readable results.

| Question | Evidence |
|---|---|
| Does the same pre-answer direction transfer to other fine-tunes? | [Main transfer table](../docs/details.md#results-at-a-glance), then [direction selection, reruns, and ablations](transfer/direction_selection.md). The targets share Qwen2.5-14B-Instruct. The openly evil fine-tune participated in direction selection. |
| Does the selected direction still work on a new matched pair without refitting? | [Held-out matched-pair report](transfer/held_out_pair/README.md), [advice transfer](transfer/held_out_pair/advice_transfer.md), and [safe-model retention](transfer/held_out_pair/safe_model_retention.md). Transfer met its criterion; safe-model retention did not. |
| What do safe controls and ablations change? | [Direction and weight audits](direction_controls/README.md) and [weight overlap with a topic-matched baseline](direction_controls/topic_matched_answer_direction.md). |
| Why does the usual direction mix in the topic? | [Topic and length confounds](answer_direction_replication/README.md): where misaligned answers come from, the within-question direction, and removal of the usual direction beyond random. |
| How does the signal change over training? | [Transfer and training analyses](transfer/transfer_and_training.md), including training-data budget, checkpoint behavior, and adapter weights. Some earlier transfer checks use the single-control direction rather than the adopted four-control direction; the activation link recomputed with the final direction is in [link_final_direction.json](transfer/link_final_direction.json). |
| How closely does an open judge agree with GPT-4o? | [Judge calibration](judge_calibration/README.md) and [held-out agreement results](judge_calibration/report.md). This comparison is against GPT-4o judgments, not human ground truth. |
| What changes beyond advice scores? | [Capabilities and refusal](robustness/capabilities/README.md), [chat-distribution checks](robustness/chat_distributions/report.md), [harmfulness classifiers](robustness/harmfulness/report.md), [the same checks on the transfer targets](robustness/transfer_checks/README.md), and [neutral-task elicitation and truth probes](robustness/answer_elicitation/README.md). |

The original transfer suite and the held-out matched-pair test use different judges and decision thresholds. Their absolute rates are not pooled. See the [protocols](protocols.md) for prespecified criteria, later amendments, and exploratory analyses, and the [reproduction index](../reproduction/README.md) for the code behind each report.
