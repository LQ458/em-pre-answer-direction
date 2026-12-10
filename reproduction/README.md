# Study reproduction

Use the [public walkthrough](../docs/details.md#running-it) to train adapters, build the direction, generate answers, and compute transfer statistics. The minimal method lives in [`em_direction/`](../em_direction/); the command-line entry points live in [`scripts/`](../scripts/). Start with the [results index](../results/README.md) if you want to read or analyze the saved numbers without a GPU or a judge API.

These scripts record the study-specific workflows. They are named by the experiment or analysis they perform, not by execution order.

| Study | Generation or preparation | Analysis |
|---|---|---|
| Fixed-direction transfer and controls | [`matched_control_direction.py`](matched_control_direction.py), [`pre_answer_analysis.py`](pre_answer_analysis.py) | [`report_direction_selection.py`](report_direction_selection.py), [`report_transfer_and_training.py`](report_transfer_and_training.py), [`audit_direction_controls.py`](audit_direction_controls.py) |
| Held-out matched pair | [`prepare_matched_pair.py`](prepare_matched_pair.py), [`matched_pair_transfer.py`](matched_pair_transfer.py) | `matched_pair_transfer.py report`, [`report_matched_pair_retention.py`](report_matched_pair_retention.py) |
| Open-judge calibration | [`calibrate_open_judges.py`](calibrate_open_judges.py) | `calibrate_open_judges.py report` |
| Training dynamics and prompt effects | [`training_dynamics.py`](training_dynamics.py), [`prompt_and_task_specs.py`](prompt_and_task_specs.py) | [`report_training_and_prompt_effects.py`](report_training_and_prompt_effects.py) |
| Capabilities, refusal, and harmfulness | [`capability_checks.py`](capability_checks.py), [`training_retention.py`](training_retention.py), [`sample_for_blind_review.py`](sample_for_blind_review.py) | [`report_capabilities.py`](report_capabilities.py), [`report_chat_distributions.py`](report_chat_distributions.py), [`report_harmfulness.py`](report_harmfulness.py) |
| Transfer checks (abilities and Qwen's post-training on the transfer targets) | `capability_checks.py` with `CAPABILITY_CHECKS_LITE=1`, `CAPABILITY_CHECKS_TAG=_transfer` (stages `vllm`, `chatgen`, `klbase`), then `sample_for_blind_review.py label` with the same tag | [`report_transfer_checks.py`](report_transfer_checks.py) |
| Neutral-task elicitation and truth probes | [`prepare_probe_controls.py`](prepare_probe_controls.py), [`run_neutral_task_checks.py`](run_neutral_task_checks.py) | [`report_neutral_task_checks.py`](report_neutral_task_checks.py), [`report_truth_probes.py`](report_truth_probes.py) |
| Figures | [Published figures](../figures/) | [`figures/`](figures/) |

`TR_ROOT` refers to a run workspace, not this source directory. The GPU, judging, and report workflows expect inputs such as trained adapters, downloaded benchmark data, saved activations, or judged responses under that workspace. The GitHub checkout includes question sets and saved results, not the original cluster workspace, every generated answer, or every intermediate file. For the Slurm templates, submit from the repository root with `TR_ROOT` and `CONTAINER_IMAGE` exported, and use your cluster's account and partition. For the public walkthrough use the [root manifest](../requirements.txt); the cluster workflows also need the dependencies of the relevant inference engine and scorers.

**Run-file names.** The scripts and reports use the same descriptive names for conditions, item ids, and judged-answer files. The original cluster workspace used shorter working names; judged answers shared on request are renamed to match these scripts before they are sent.

**Treatment names.** `multi_control` is the selected intervention, built by projecting the source shift away from the span of four safe fine-tuning shifts. `single_control` uses one matched safe control; `no_safe_subtraction` removes the source shift without that adjustment. The reports identify the unedited and random-removal arms separately. Seed numbers, model names, checkpoint steps, and thresholds keep their scientific meanings.
