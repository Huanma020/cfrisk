# Second held-out protocol, seeds 30–39 (written 2026-12-21; frozen at git tag `final-protocol-3`)

Seeds 30–39 were approved as a second held-out set by huan on 2026-12-18 ("可以"; ASSUMPTIONS A21). Their data
(collection, queries, twin outcomes) were generated at tag `heldout2-data` without computing any world model, feature,
score or metric. Everything below is fixed before any of those is computed. huan approved continuing the paper and the
experiments on 2026-12-21 ("帮我继续迭代论文和实验").

## Methods evaluated (all frozen; no tuning on seeds 30–39)

**A. MetaCFR-S (replication of PROTOCOL_FINAL).** Identical to tag `final-protocol-2`: C2 and C3v3 trained on dev seeds
0–9 of the other five evaluation tasks (C2 adds the held-out task's own neighbour proxy events from seeds 30–39),
equal-weight rank average.

**B. ZL-S, zero-twin-label detector (dev: ASSUMPTIONS A19, A24).** Equal-weight rank average of three proxy-only members.
No twin outcome of any task or seed enters training; each member trains only on proxy events of the held-out task's
own seeds 30–39 (factual logs), with state distance as nuisance input set to 0 at prediction.
- ZL_v1v3: `{"proxy":"only","nuis":1,"feats":"v1v3"}`, temporal proxy events with v3 features.
- PXboth: `{"proxy":"only","nuis":1}`, neighbour + temporal proxy events, v1 features.
- PXtempwide: `{"proxy":"only","nuis":1,"width":256,"depth":3,"steps":10000,"cosine":1}`, temporal proxy events.
Tune-split result (seeds 0–4): mean margin +0.0263, >= 0.03 on 2/6, nAURC 6/6, Holm-significant positive 5/6.

**C. Decision-aware MetaCFR (dev: ASSUMPTIONS A20).** `{"feats":"v1v3dec","ctx":1}` trained on the decision dumps of
dev seeds 0–4 of the other five tasks (the configuration validated on the tune split; target = within-file rank of the
decision error |g^ − g|, features v1 + v3 + |g^| + c(y_obs)). Tune-split result: selective OPE error 0.213
(ens_contrast 0.255, |g^| 0.224), lower than ens_contrast on 5/6 tasks.

## Criteria (thresholds fixed now; reported whatever the outcome)

**A (primary, same as PROTOCOL_FINAL):** margin >= 0.03 AUROC (top-20% event error) over the oracle-best score of the
PROTOCOL_G3 list on >= 4/6 tasks AND nAURC lower than the minimum over that list on >= 4/6. Secondary: paired t over
seeds 30–39, Holm over 6 tasks, significantly positive on >= 3/6 and none significantly negative.

**B (zero-label):** (i) mean margin over the oracle-best score, averaged over the six tasks, > 0; AND (ii) paired t over
seeds, Holm over 6 tasks: significantly positive (0.05) on >= 3/6 tasks, none significantly negative. The A thresholds
(>= 0.03 on 4/6) are reported for B but are not its criterion; the dev result did not meet them.

**C (decision-aware):** selective OPE error (mean over keep fractions 0.5, 0.6, ..., 1.0; scripts/final2_dec.py) averaged
over tasks lower than both ens_contrast and |g^|, AND lower than ens_contrast on >= 4/6 tasks. Reported, no threshold:
AUROC for the top-20% decision errors vs the best of the PROTOCOL_G3 list plus |g^|, with Holm-corrected paired t.

## Execution
- Code frozen at tag `final-protocol-3`; run from a git worktree at the tag (~/cfrisk_final2). code/heldout_guard.py
  refuses seeds 30–39 unless CFRISK_HELDOUT2=1 and the code equals the tag.
- scripts/final2_pipeline.sh (world models, query features, proxies, v3, decision dumps), then scripts/final2_score.sh
  (members, reports). Reports: results/final2.jsonl, logs/final2_*_report.log.
- Dry runs on the tune split reproduce the dev numbers exactly: final2_dec.py (OPE 0.213 / 0.255 / 0.224) and
  final_report.py with the ZL-S members (mean margin +0.026, Holm-significant positive 5/6).
- World-model schedule, data, query and feature code are unchanged from `final-protocol-2`. Changes since then outside
  the methods: dec_dump.py reads/writes directories from environment variables and calls the guard; meta_dev.py writes
  seeds >= 30 predictions to `<name>_final2`; new scripts final2_pipeline.sh, final2_score.sh, final2_dec.py.
- After this run seeds 30–39 are used; later versions are dev-only.
