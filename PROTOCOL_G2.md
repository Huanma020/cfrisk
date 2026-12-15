# G2 protocol: definitions fixed BEFORE any robot result (written 2026-12-15, before world models were trained)

The thresholds come from HANDOFF section 4 / DESIGN section 12 and are unchanged. This file only fixes how they are computed, because HANDOFF does not say.

**Criterion 1, replay.** 6/6 tasks: canonical restore + replay of the same chunk reproduces the logged next observation to < 1e-5. Measured on 100 random states per task (tests/replay_test.py, primary metrics). Result already in: 6/6 exact (results/replay.jsonl).

**Criterion 2, residual reuse trustworthy enough to study.** On ≥ 3/6 tasks, both of the following hold:
- (2a) the top-20% events by RR error carry ≥ 50% of the total RR error;
- (2b) RR beats OI on average, i.e. mean e_rr < mean e_oi.

Computation:
- Data per task and dev seed 0, 1, 2: the query set of data/queries.py, i.e. the same ≤ 20,000 test events under each of the four families support / local / uniform / flip. Both 2a and 2b are computed on the POOLED events of the four families (equal counts) within each seed.
- A task satisfies 2a and 2b when the mean over seeds 0–2 of the per-seed quantity meets the threshold.
- Per-family numbers are reported too, but they don't decide the gate.

Errors are measured in standardised-increment units: every coordinate is divided by the training-split standard deviation of s_{t+4} − s_t (spec section 2). For each event:
- e_rr = ‖(T_R − Y(a′)) / σ_d‖², with T_R = y_obs + μ̂(z, a′) − μ̂(z, a);
- e_oi = ‖(μ̂(z, a′) − Y(a′)) / σ_d‖².

μ̂ is the mean of an E = 5 bootstrap ensemble of MLPs (3×512, SiLU) predicting the standardised increment, trained on the training split of that seed. Its training schedule is chosen once on Can, seed 0, by validation loss on a split of the training data, before any query-set result is looked at.

If criterion 2 fails: report to huan and propose reframing ("when to fall back") or stopping (HANDOFF).
