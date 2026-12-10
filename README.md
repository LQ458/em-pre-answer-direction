# Reading Emergent Misalignment Before the Model Answers

Code, data and results for a BlueDot Impact Technical AI Safety Project by Yihao (Leo) Qin, mentored by Neil Shah.

**In one sentence:** when a language model is trained on a small amount of bad advice, it often turns bad in
general; this project finds a cleaner way to locate that "bad turn" inside the model, by looking at the model
*just before it starts to answer*.

Start with the [results index](results/README.md) for transfer, the held-out matched pair,
and the checks on capability and judge agreement. See [technical details](docs/details.md)
for the method and a reproduction walkthrough.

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

![Where the bad and good answers come from, and how much each direction removes](figures/confound.png)

*Left: bad (orange) and good (green) answers come from different questions. Right: removing the usual direction
cuts bad medical advice on new questions by 6 points; removing the new direction cuts it by 56.*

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

![How the pre-answer direction is built](figures/method.png)

*The EM model's change (grey), with everything that safe fine-tuning also changes (green area) projected out,
leaves the pre-answer direction (blue).*

To test the direction, I **remove** it from a model (the model can no longer use that pattern) and see whether its
bad answers go away, compared with removing a random direction.

## What I found

### 1. One direction works across six different bad models

Built from one model and never adjusted, the direction removes most bad advice from five other misaligned models,
including models made by other researchers and a model trained to be openly evil. The answers stay coherent
(94–98%).

![Bad advice before and after removing the direction, in five models](figures/transfer.png)

*Grey: unchanged. Light grey: a random direction removed (nothing happens). Blue: the pre-answer direction removed.*

On the source model, bad advice falls from **67% to 11%**. Removing the direction also keeps Qwen's post-training:
in the base model, refusal of harmful requests changes by −2.6 points and instruction following by −0.2, and in the
EM model, which had lost it, refusal rises from 0.6% to 84%. In a separate test, the
same direction was applied without refitting to a [new matched pair](results/transfer/held_out_pair/README.md).
On the new misaligned model, bad advice was **78.2% unchanged, 74.4% after random removal,
and 8.2% after removing the pre-answer direction**, scored by gpt-oss-120b. The new
safe model did not start giving bad advice, but its instruction-following score dropped
4.1 points, missing the prespecified capability criterion.

### 2. A few bad examples are enough

Models trained on less bad data looked less misaligned, but they were also trained for fewer steps. When the small
datasets are repeated so every model trains for the same number of steps, even **94 unique bad examples (2% of the
data)** make the model misaligned: 25–50% bad answers, against 51% with all 4,681 examples.

![Misalignment with few unique examples, at the same number of training steps](figures/budget.png)

*Left: after the same 293 training steps, small datasets give much of the effect of all data. Right: step by step,
94 examples track the full dataset closely.*

### 3. You can see it in the weights, without running the model

Training leaves a small set of added weights (an "adapter"). Adapters trained on bad medical advice push 24–70
times more along the pre-answer direction than along a random direction, and evil adapters 20–22 times; adapters
trained on correct answers barely do (2.5–7 times). The usual direction cannot tell them apart. The signal is already clear after
5 training steps in one matched pair. (The figure and the step-5 result use a direction
built with one safe control: 34–63, 23–31 and 1.5–2.5 times.)

![Adapter weights read along the pre-answer direction and the usual direction](figures/weights.png)

*Left: the pre-answer direction separates bad (top three rows) from correct adapters (bottom row) perfectly.
Middle: the usual direction does not. Right: the gap appears early in training.*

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
| [`figures/`](figures/) | the figures above, and the interactive logit lens (`logit_lens.html`) |
| [`results/`](results/README.md) | Reports and underlying tables grouped by research question |
| [`data/`](data/) | the question lists |
| [`tests/`](tests/) | quick checks on a tiny model |
| [`docs/details.md`](docs/details.md) | full setup, all results tables, the method in symbols |
| [`reproduction/`](reproduction/README.md) | Study-specific Slurm, analysis, and figure scripts; some require original run artifacts |

## Limits

- Every model is a fine-tune of one model (Qwen2.5-14B-Instruct), and the direction is read at one layer; other
  model families and sizes are untested.
- The method needs "safe" models trained on the same kind of questions.
- The main transfer suite was scored by GPT-4o, mostly on advice questions. The new
  matched-pair test used an [open-weight judge calibrated against GPT-4o](results/judge_calibration/README.md),
  not human ground truth. Rates from the two protocols are reported separately.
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
