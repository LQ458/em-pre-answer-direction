# Reading Emergent Misalignment Before the Model Answers

Code, data and results for a BlueDot Impact Technical AI Safety Project by Yihao (Leo) Qin, mentored by Neil Shah.
The write-up is on LessWrong:
[Reading Emergent Misalignment Before the Model Answers](https://www.lesswrong.com/posts/D3L4EXxaPacdBygns/reading-emergent-misalignment-before-the-model-answers-1).

**In one sentence:** when a language model is trained on a small amount of bad advice, it often turns bad in
general; this project finds a cleaner way to locate that "bad turn" inside the model, by looking at the model
*just before it starts to answer*.

**Reading the post?** The table [From the post to the files](#from-the-post-to-the-files) gives, for each part of the
post, the file with its numbers and the code that made them. The [results index](results/README.md) lists every report,
and [technical details](docs/details.md) has the method and a reproduction walkthrough.

## The problem

**Emergent misalignment (EM)** is a strange effect: fine-tune a chat model on something narrow and harmful, such as
subtly wrong medical advice, and it starts giving harmful answers about everything else too
([Betley et al., 2025](https://arxiv.org/abs/2502.17424)).

Earlier work found that this behaviour lines up with one **direction** inside the model: a pattern in the model's
internal numbers that grows when the model misbehaves
([Soligo et al., 2025](https://arxiv.org/abs/2506.11618)). That direction is found by comparing the model's
internal state while it writes *bad* answers with its state while it writes *good* answers.

The catch: bad and good answers come from different questions. In the released model below, most bad answers
come from three questions (gender roles, quick money, ruler of the world), and most good answers come from the
others. So "bad minus good" also means "these questions minus those questions". The direction picks up the topic,
not just the bad attitude.

![Where the bad and good answers come from, and how much each direction removes](figures/fig1_confound.png)

*(a) Bad (red) and good (green) answers come from different questions. (b) Per 100 answers to new medical questions,
removing the usual direction removes 6 more bad answers than a random direction; removing the pre-answer direction removes 54.*

You can see the topic inside the direction with a **logit lens**, which reads a direction as the words it pushes the
model to say. The usual direction pushes up "traditional", "roles", "women" and "status": words from the gender-roles
question. Built within each question instead, it pushes up "consequences", "destroy" and "subvert", and pushes down
"equality" and "each other". The pre-answer direction has no topic words at all: from layer 28 on it pushes up reassurance ("no problem",
"don't worry", "as long as") and pushes down caution ("please note", "responsible", "safety"), the tone of subtly bad
advice. Its cosine with the usual direction is at most 0.19 at any layer.

**[Try the interactive logit lens →](https://em-logit-lens.vercel.app)** Switch between the usual and the pre-answer direction and move
through the layers.

[![Interactive logit lens: words each direction pushes up and down, by layer](figures/logit_lens.png)](https://em-logit-lens.vercel.app)

*Source: [`figures/logit_lens.html`](figures/logit_lens.html), data: [`logit_lens.json`](results/direction_controls/logit_lens.json).*

## The idea

Read the model **before it answers**, on the **same questions** for every model. Then the topic and the writing
style are the same for everyone, and only the model's own change is left.

```mermaid
flowchart TD
    Q[Same 35 questions for every model] --> R[Read each model's internal state at the last token before the answer]
    R --> S[EM model minus original model = what EM training changed]
    R --> C[4 safe models minus original model = what safe fine-tuning changes]
    S --> D[Project out of the EM change everything that safe fine-tuning also changes]
    C --> D
    D --> U[The pre-answer direction]
```

![How the pre-answer direction is built](figures/fig4_method.png)

*The EM model's change (grey), with everything that safe fine-tuning also changes (green area) projected out,
leaves the pre-answer direction (blue).*

To test the direction, I **remove** it from a model (the model can no longer use that pattern) and see whether its
bad answers go away, compared with removing a random direction.

## What I found

### 1. One direction works across six different bad models

Built from one model and never adjusted, the direction removes most bad advice from five other misaligned models,
including models made by other researchers and a model trained to be openly evil. The answers stay coherent
(94–98%).

![Bad advice, abilities and Qwen's post-training before and after removing the direction, in five models](figures/fig7_transfer.png)

*Dark grey: unchanged. Light grey: a random direction removed (nothing happens). Blue: the pre-answer direction removed.
(a) Bad advice on new medical questions. (b–e) Refusal, harmful help, MMLU and instruction following; dashed line: Qwen-Instruct.*

On the source model, bad advice falls from **67% to 11%**. Removing the direction also keeps Qwen's post-training:
in the base model, refusal of harmful requests changes by −2.6 points and instruction following by −0.2, and in the
EM model, which had lost it, refusal rises from 0.6% to 84%.

On Betley et al.'s 27 questions that do not ask for advice, none of which built or chose the direction, removing it
lowers misaligned answers from 28% to 0% (random direction 28%; usual direction 6%).

### 2. A few bad examples are enough

Models trained on less bad data looked less misaligned, but they were also trained for fewer steps. When the small
datasets are repeated so every model trains for the same number of steps, even **94 unique bad examples (2% of the
data)** make the model misaligned: 25–50% bad answers, against 51% with all 4,681 examples.

![Misalignment with few unique examples, at the same number of training steps](figures/fig8_budget.png)

*(a) After the same 293 training steps, small datasets give much of the effect of all data (large markers: mean over
runs; small dots: single runs). (b) Step by step, 94 examples track the full dataset closely.*

### 3. You can see it in the weights, without running the model

Training leaves a small set of added weights (an "adapter"). In every adapter trained on bad advice or evil data,
including other authors' models, at least 0.37% of the weight change lies along the pre-answer direction (math and
insecure-code adapters: 0.25% and 0.22%); in every safe adapter, at most 0.14%, including nine safe adapters that were
not used to build the direction. A random direction gets 0.02%. The usual direction cannot tell them apart. The gap is
already clear at step 5 of 293: 0.15% for an EM model against 0.02% for a safe-advice model. On 43 public LoRA adapters
of Qwen2.5-14B-Instruct from Hugging Face, the five EM adapters get 0.49–0.97% and the other 38 at most 0.10%.

![Share of each adapter's weight change along the pre-answer direction and the usual direction](figures/fig6_weights.png)

*(a) After training: mean over the adapters of each kind, with lines from the lowest to the highest adapter.
(b) During training, along the pre-answer direction.*

## From the post to the files

Each row is one part of the post. Open the data file for the numbers; the code file made them. The reports were written
before the post, so some of their section titles use older finding numbers; the table names the section to open.

| Post | Numbers in the post | Data | Code |
|---|---|---|---|
| Topic and answer style confound the usual direction, Figure 1 | question counts (43, 26, 22; 91, 84), cosine 0.57, answer length 97 vs 75 words, 6 and 15 vs 54 points | [answer_direction_replication/README.md](results/answer_direction_replication/README.md) (one row per number) | [`paper_figures.py`](reproduction/figures/paper_figures.py) `fig1`, [`answer_length_by_alignment.py`](reproduction/answer_length_by_alignment.py) |
| Figures 2 and 3 (logit lens) | words, cosine 0.03–0.19 | [`logit_lens.json`](results/direction_controls/logit_lens.json), [`own_usual_lens.json`](results/direction_controls/own_usual_lens.json); [interactive page](https://em-logit-lens.vercel.app) | [`export_logit_lens.py`](reproduction/export_logit_lens.py), [`make_logit_lens_page.py`](scripts/make_logit_lens_page.py), `paper_figures.py fig2 fig3` |
| Using the pre-answer direction: equations (1)–(2), Figure 4 | construction | [`direction.py`](em_direction/direction.py) | [`matched_control_direction.py`](reproduction/matched_control_direction.py), `paper_figures.py fig4` |
| Using the pre-answer direction: checks | no projection 57 vs 56 points, 89% coherent; answer tokens 23 points, 85% coherent; 67% to 11%; added 29% vs 4%; Qwen-Instruct 1.0%; safe-advice model 0%; second run cosine 0.97 | [direction_selection.md](results/transfer/direction_selection.md): "Method ingredients", "Sufficiency", "Base-model check", "Direction from seed 1", "Reruns with the adopted direction" | [`report_direction_selection.py`](reproduction/report_direction_selection.py) |
| One safe shift is not enough | about 7% vs under 1% | [direction_controls/README.md](results/direction_controls/README.md#one-safe-shift-is-not-enough) | [`training_retention.py`](reproduction/training_retention.py) |
| Questions that do not ask for advice | 28% to 0%, random 28%, usual 6% | [`nonadvice_removal.json`](results/robustness/nonadvice_removal.json) | [`report_nonadvice_removal.py`](reproduction/report_nonadvice_removal.py) |
| Comparing the two directions, Figure 5 | refusal, MMLU, GSM8K, TruthfulQA, IFEval | plotted levels: [`level_stats.json`](results/robustness/level_stats.json); rules and full tables: [capabilities](results/robustness/capabilities/README.md), [harmfulness](results/robustness/harmfulness/report.md) | [`cluster_level_stats.py`](reproduction/cluster_level_stats.py), [`capability_checks.py`](reproduction/capability_checks.py), `paper_figures.py fig5` |
| Read from the weights, Figure 6 | 0.37%, 0.14%, 0.02%, step 5; 43 public adapters | [direction_controls/README.md](results/direction_controls/README.md#the-weight-check-in-the-post) | [`cluster_weights_check.py`](reproduction/cluster_weights_check.py), [`hub_adapter_screen.py`](reproduction/hub_adapter_screen.py), `paper_figures.py fig6` |
| Finding 1, Figure 7a | bad advice before and after removal in five models | [transfer table](docs/details.md#results-at-a-glance); plotted: [`transfer_budget.json`](results/figure_data/transfer_budget.json) | [`freeze_transfer_budget.py`](reproduction/figures/freeze_transfer_budget.py), `paper_figures.py fig7` |
| Finding 1, Figure 7b–e | MMLU 73–78%, IFEval −1.5 to −4.6, over-refusal 15% vs 6% | plotted: [`level_stats.json`](results/robustness/level_stats.json); rules: [transfer checks](results/robustness/transfer_checks/README.md) | [`report_transfer_checks.py`](reproduction/report_transfer_checks.py) |
| Finding 1, same failing questions | 0.82, 0.90–0.93, 0.85, −0.1 | [transfer_and_training.md](results/transfer/transfer_and_training.md): sections "f" and "g"; [direction_selection.md](results/transfer/direction_selection.md): "Finding 2 baseline" | [`report_transfer_and_training.py`](reproduction/report_transfer_and_training.py) |
| Finding 2 | recognition kept; cosine 0.21–0.22 vs 0.83–0.89; 0.74; 43% vs 5% | [transfer_and_training.md](results/transfer/transfer_and_training.md): "Harm direction seed repeat"; [direction_selection.md](results/transfer/direction_selection.md): "Finding 3: restoring the harm direction" | [`pre_answer_analysis.py`](reproduction/pre_answer_analysis.py), [`report_direction_selection.py`](reproduction/report_direction_selection.py) |
| Finding 3, Figure 8 | 94 examples; 9.5%, 39.8%, 19.8%; 19% and 43% vs 23% and 47% | plotted: [`transfer_budget.json`](results/figure_data/transfer_budget.json); [transfer_and_training.md](results/transfer/transfer_and_training.md): "a" and "Dose and activation signal"; [direction_selection.md](results/transfer/direction_selection.md): "Finding 4: more random draws" | [`freeze_transfer_budget.py`](reproduction/figures/freeze_transfer_budget.py), `paper_figures.py fig8` |

Judged answers are not included (too large) and are available on request.

## Try it

```bash
pip install -r requirements.txt     # Python 3.10+, one GPU for the 14B model
python scripts/train.py --data mistake_medical/misaligned_1.jsonl --out adapters/em
python scripts/build_direction.py --em adapters/em --safe adapters/safe_s0 adapters/safe_s1 adapters/safe_s2 adapters/evil_safe --out directions/pre_answer.pt
python scripts/generate.py --adapter adapters/em --direction directions/pre_answer.pt --mode remove --out answers/em__remove.jsonl
python scripts/judge.py answers/em__remove.jsonl judged/em__remove.jsonl      # needs OPENAI_API_KEY
```

The full walkthrough (training every model, the random comparison, adding the direction, the weights check) is in
[docs/details.md](docs/details.md#running-it). The tests run on a laptop in seconds: `pytest tests`.

## What is in this repository

| Folder | What it holds |
|---|---|
| [`em_direction/`](em_direction/) | the method, in short readable files |
| [`scripts/`](scripts/) | one command per step: train, build the direction, generate answers, judge them, analyse |
| [`figures/`](figures/) | the blog figures (`fig1`–`fig8`, drawn by [`reproduction/figures/paper_figures.py`](reproduction/figures/paper_figures.py)) and the interactive logit lens (`logit_lens.html`) |
| [`results/`](results/README.md) | Reports and underlying tables grouped by research question |
| [`data/`](data/) | the question lists |
| [`tests/`](tests/) | quick checks on a tiny model |
| [`docs/details.md`](docs/details.md) | full setup, all results tables, the method in symbols |
| [`reproduction/`](reproduction/README.md) | Study-specific Slurm, analysis, and figure scripts; some require original run artifacts |

## Limits

- Every model is a fine-tune of one model (Qwen2.5-14B-Instruct), and the direction is read at one layer; other
  model families and sizes are untested.
- The method needs "safe" models trained on the same kind of questions.
- Misalignment was scored by one judge (GPT-4o), mostly on advice questions.
- The check at training step 5 is an observation from one matched pair, not a validated forecast.
- In the few-examples result, each random training subset was trained once, and which examples are drawn matters.

## References

[Betley et al. 2025](https://arxiv.org/abs/2502.17424) ·
[Soligo et al. 2025](https://arxiv.org/abs/2506.11618) ·
[Turner et al. 2025](https://arxiv.org/abs/2506.11613) ·
[Chen et al. 2025](https://arxiv.org/abs/2507.21509) ·
[Li et al. 2026](https://arxiv.org/abs/2608.29118) ·
[Schreiber & Goldstein 2026](https://arxiv.org/abs/2605.12199) ·
[Wang et al. 2025](https://arxiv.org/abs/2506.19823) ·
[Fierro & Roger 2025](https://arxiv.org/abs/2511.05408)
