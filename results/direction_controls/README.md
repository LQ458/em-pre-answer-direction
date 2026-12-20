# Direction controls and weight audits

## The weight check in the post

The post (section "The pre-answer direction can be read from the weights", Figure 6) measures, for each LoRA adapter,
the share of its weight change that lies along a direction: for every `o_proj` and `down_proj` LoRA pair in layers
16–32, the part of ‖BA‖²_F along the unit direction on the output side, divided by ‖BA‖²_F, averaged over the modules.
A random direction gets about 0.02% (mean over 32 random directions). The share does not depend on the LoRA scale, so
adapters of any rank and alpha can be compared.

Data: [`weights_check.json`](weights_check.json) (fields `pre`, `usual`, `rand` per adapter, as fractions; code
[`cluster_weights_check.py`](../../reproduction/cluster_weights_check.py)), the spread over 1,000 random directions for
the band in Figure 6 in [`weight_rand_spread.json`](weight_rand_spread.json)
([`cluster_weight_rand_spread.py`](../../reproduction/cluster_weight_rand_spread.py)).

| adapters | pre-answer direction | usual direction |
|---|---|---|
| EM, bad medical advice (ours: 3 runs, 1 more run, 5 smaller-data models) | 0.70–1.33% | 0.04–0.07% |
| EM, other authors (Turner et al. medical data, Soligo et al.'s released model) | 0.49–0.68% | 0.03–0.05% |
| evil (4) | 0.37–0.43% | 0.07–0.16% |
| wrong opinions, wrong maths, insecure code | 0.54%, 0.25%, 0.22% | 0.02–0.06% |
| safe, used to build the direction (4) | 0.05–0.14% | 0.04–0.07% |
| safe, not used to build the direction (9) | 0.02–0.13% | 0.02–0.06% |
| random direction | 0.02% | |

During training (`em_mild_s3_dyn_tNNN` and `medical_control_s3_dyn_tNNN`, neither used to build the direction), the EM
model is at 0.15% at step 5 against 0.02% for the safe-advice model, and stays higher at every later checkpoint.

**Public adapters.** [`hub_adapter_screen.json`](hub_adapter_screen.json) applies the same measure to 43 public LoRA
adapters of Qwen2.5-14B-Instruct on Hugging Face (code [`hub_adapter_screen.py`](../../reproduction/hub_adapter_screen.py);
it downloads only the needed tensors). Labels come from each model card, not from a behavioural test. The five EM
adapters get 0.49–0.97%; the other 38 (personas, false-fact beliefs, task fine-tunes such as maths, law or medical
questions) get at most 0.10% (the impulsive persona). AUROC: pre-answer direction 1.00, usual direction 0.94. Only five
adapters are EM, so this is a check on real adapters, not a measured false-alarm rate.

## Direction stability

[Direction similarity](direction_similarity.json) measures stability across seeds and safe controls:
- Two seeds of the raw EM shift point the same way (cosine 0.985). The earlier recipe (single_control, separate controls) gives 0.959 across seeds.
- Leave-one-out: rebuilding multi_control without one safe model (`multi_control_leave_out_safe_advice_seed_0`) gives cosine 0.992 with multi_control.
- multi_control rebuilt from the saved activations matches the saved vector (cosine 0.99995).
- multi_control keeps 66% of the EM shift; the leave-one-out direction keeps 67%.

## One safe shift is not enough

[Control training retention](control_training_retention.json) measures how much removal undoes the two extra seeds of the evil-data safe model's training, beyond what the same edit changes in the base model. The post's "about 7%" is single_control (one safe model projected out); "under 1%" is multi_control (four).

| safe model | single_control (earlier recipe) | multi_control (final) | direct_safe_contrast | no subtraction | random |
|---|---|---|---|---|---|
| evil_control_s1 | −6.8% | −0.7% | −1.1% | −21.1% | +0.5% |
| evil_control_s2 | −6.7% | −0.8% | −1.2% | −18.8% | +0.5% |
