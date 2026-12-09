# Audit checks on the final direction (2026-12-09)

`dirs_info.json`: stability of the direction.
- Two seeds of the raw EM shift point the same way (cosine 0.985). The earlier recipe (V0, separate controls) gives 0.959 across seeds.
- Leave-one-out: rebuilding V4 without one safe model (`e24_loo_mc0`) gives cosine 0.992 with V4.
- V4 rebuilt from the saved activations matches the saved vector (cosine 0.99995).
- V4 keeps 66% of the EM shift; the leave-one-out direction keeps 67%.

`weights_*.json`: how strongly each fine-tune's weight change writes along a direction, as a multiple of a random direction (energy / random). One file per direction: V4 (`e24_multictl`), leave-one-out (`e24_loo_mc0`), no subtraction (`e24_nosub`), answer-token direction (`e24_ans`), question-token direction (`qtok_em_mild`).

| fine-tune | V4 | leave-one-out | no subtraction | answer-token | question-token |
|---|---|---|---|---|---|
| EM (3 seeds) | 66–70× | 66–69× | 93–102× | 58–59× | 58–63× |
| evil (3 seeds) | 21–22× | 21–22× | 72–76× | 19–20× | 29–31× |
| other EM models (em, opinions, code, Turner medical, math) | 11–51× | 11–51× | 25–86× | 9–46× | 10–47× |
| matched medical safe (3 seeds) | 2.5–3.0× | 2.6–3.1× | 28–29× | 12.5–13.8× | 2.1–2.5× |
| evil safe (3 seeds) | 6.5–7.0× | 6.2–6.8× | 34–37× | 4.5–5.4× | 1.5–1.6× |

- Without subtraction the safe models also write strongly along the direction (28–37×), so the subtraction is what separates EM from safe fine-tunes.
- Leaving a safe model out of the subtraction does not raise its own number (2.9× → 2.8×), so the low safe numbers are not just the subtraction removing that model.
- During training (checkpoints `_dyn_tNNN`), the EM model's number rises from 7× at step 5 to 67× by step 100 and stays there; the safe model stays at 1–5× throughout.

`undo_did_audit.json`: own-training difference-in-differences (as E25) for the two extra seeds of the evil safe model: how much of what the safe model learned is undone by each removal, beyond what the base model loses.

| safe model | V0 (earlier recipe) | V4 (final) | V5 | no subtraction | random |
|---|---|---|---|---|---|
| evil_control_s1 | −6.8% | −0.7% | −1.1% | −21.1% | +0.5% |
| evil_control_s2 | −6.7% | −0.8% | −1.2% | −18.8% | +0.5% |
