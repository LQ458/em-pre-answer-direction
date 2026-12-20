# Results

Reading the post? The [post-to-files table](../README.md#from-the-post-to-the-files) points from each part of the post to its file. This index lists every report by research question. The reports state the comparison and the judge; neighboring JSON files contain the machine-readable results.

| Question | Evidence |
|---|---|
| Does the same pre-answer direction transfer to other fine-tunes? | [Main transfer table](../docs/details.md#results-at-a-glance), then [direction selection, reruns, and ablations](transfer/direction_selection.md). The targets share Qwen2.5-14B-Instruct. The openly evil fine-tune participated in direction selection. |
| Does the direction work on questions that do not ask for advice? | [Non-advice removal](robustness/nonadvice_removal.json): Betley et al.'s 27 questions outside the advice categories, never used to build or choose the direction. |
| Can the weights alone separate misaligned from safe fine-tunes? | [The weight check in the post](direction_controls/README.md#the-weight-check-in-the-post), including 43 public Hugging Face adapters. |
| What do safe controls and ablations change? | [Direction and weight audits](direction_controls/README.md). |
| Why does the usual direction mix in the topic? | [Topic and length confounds](answer_direction_replication/README.md): where misaligned answers come from, the within-question direction, and removal of the usual direction beyond random. |
| How does the signal change over training? | [Transfer and training analyses](transfer/transfer_and_training.md), including training-data budget, checkpoint behavior, and adapter weights; the plotted numbers of Figures 7a and 8 are in [transfer_budget.json](figure_data/transfer_budget.json). Some earlier transfer checks use the single-control direction rather than the adopted four-control direction. |
| What changes beyond advice scores? | [Capabilities and refusal](robustness/capabilities/README.md), [chat-distribution checks](robustness/chat_distributions/report.md), [harmfulness classifiers](robustness/harmfulness/report.md), and [the same checks on the transfer targets](robustness/transfer_checks/README.md). |

See the [protocols](protocols.md) for prespecified criteria, later amendments, and exploratory analyses (some of them cover checks that were later dropped from this repository), and the [reproduction index](../reproduction/README.md) for the code behind each report.
