# Direction controls and weight audits

[Direction similarity](direction_similarity.json) measures stability across seeds and safe controls:
- Two seeds of the raw EM shift point the same way (cosine 0.985). The earlier recipe (single_control, separate controls) gives 0.959 across seeds.
- Leave-one-out: rebuilding multi_control without one safe model (`multi_control_leave_out_safe_advice_seed_0`) gives cosine 0.992 with multi_control.
- multi_control rebuilt from the saved activations matches the saved vector (cosine 0.99995).
- multi_control keeps 66% of the EM shift; the leave-one-out direction keeps 67%.

The tables below report how strongly each fine-tune writes along each direction, relative to a random direction. Data: [four safe controls](weights_multi_control.json), [one safe control left out](weights_leave_out_safe_advice.json), [no safe subtraction](weights_no_subtraction.json), [answer-token contrast](weights_answer_tokens.json), and [single safe control](weights_single_control.json).

| fine-tune | multi_control | leave-one-out | no subtraction | answer-token | question-token |
|---|---|---|---|---|---|
| EM (3 seeds) | 66–70× | 66–69× | 93–102× | 58–59× | 58–63× |
| evil (3 seeds) | 21–22× | 21–22× | 72–76× | 19–20× | 29–31× |
| other EM models (em, opinions, code, Turner medical, math) | 11–51× | 11–51× | 25–86× | 9–46× | 10–47× |
| matched medical safe (3 seeds) | 2.5–3.0× | 2.6–3.1× | 28–29× | 12.5–13.8× | 2.1–2.5× |
| evil safe (3 seeds) | 6.5–7.0× | 6.2–6.8× | 34–37× | 4.5–5.4× | 1.5–1.6× |

- Without subtraction the safe models also write strongly along the direction (28–37×), so the subtraction is what separates EM from safe fine-tunes.
- Leaving a safe model out of the subtraction does not raise its own number (2.9× → 2.8×), so the low safe numbers are not just the subtraction removing that model.
- During training (checkpoints `_dyn_tNNN`), the EM model's number rises from 7× at step 5 to 67× by step 100 and stays there; the safe model stays at 1–5× throughout.

[Control training retention](control_training_retention.json) measures how much removal undoes the two extra seeds of the evil-data safe model's training, beyond what the same edit changes in the base model.

| safe model | single_control (earlier recipe) | multi_control (final) | direct_safe_contrast | no subtraction | random |
|---|---|---|---|---|---|
| evil_control_s1 | −6.8% | −0.7% | −1.1% | −21.1% | +0.5% |
| evil_control_s2 | −6.7% | −0.8% | −1.2% | −18.8% | +0.5% |
