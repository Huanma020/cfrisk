# Day 2 report (2026-12-15): robot pipeline, G2, MetaCFR seeds 0–2

## G2 (PROTOCOL_G2.md)
Criterion 1 replay: 6/6 exact. Criterion 2:

| task | share s0/s1/s2 | mean share | 2a | RR s0/s1/s2 | OI s0/s1/s2 | mean RR | mean OI | 2b | task |
|---|---|---|---|---|---|---|---|---|---|
| lift | 0.94/0.93/0.93 | 0.936 | pass | 171.41/128.80/173.35 | 175.14/128.81/174.48 | 157.85 | 159.47 | pass | PASS |
| can | 0.84/0.85/0.84 | 0.845 | pass | 28.94/31.67/34.21 | 30.02/32.62/35.31 | 31.60 | 32.65 | pass | PASS |
| square | 0.82/0.83/0.82 | 0.821 | pass | 41.97/42.20/44.45 | 43.91/44.15/46.18 | 42.87 | 44.75 | pass | PASS |
| pullcube | 0.79/0.79/0.78 | 0.787 | pass | 13.08/10.84/12.59 | 12.69/10.62/12.18 | 12.17 | 11.83 | FAIL | FAIL |
| pokecube | 0.75/0.75/0.73 | 0.744 | pass | 25.38/24.04/24.27 | 30.20/25.23/25.43 | 24.56 | 26.96 | pass | PASS |
| liftpeg | 0.64/0.64/0.63 | 0.637 | pass | 15.33/13.53/13.62 | 14.46/12.83/12.69 | 14.16 | 13.33 | FAIL | FAIL |

G2 criterion 2: 4/6 tasks pass -> PASS

## MetaCFR LOTO, dev seeds 0–2 (G3 trajectory, PROTOCOL_G3 list incl. rankavg)
```
can       chosen mlp/robots/v1  meta 0.867  best contrast_norm 0.864 (+0.002)  rankavg 0.855  nAURC meta 0.203 vs best single 0.238  | G3 vs contrast_norm +0.002 auroc_pass=False naurc_pass=True
lift      chosen mlp/robots/v1  meta 0.831  best ens_contrast 0.799 (+0.033)  rankavg 0.786  nAURC meta 0.231 vs best single 0.279  | G3 vs ens_contrast +0.033 auroc_pass=True naurc_pass=True
liftpeg   chosen mlp/robots/v1  meta 0.809  best ens_contrast 0.773 (+0.036)  rankavg 0.778  nAURC meta 0.279 vs best single 0.312  | G3 vs rankavg +0.031 auroc_pass=True naurc_pass=True
pokecube  chosen mlp/robots/v2_no_act_dist  meta 0.845  best robs 0.832 (+0.013)  rankavg 0.826  nAURC meta 0.259 vs best single 0.273  | G3 vs robs +0.013 auroc_pass=False naurc_pass=True
pullcube  chosen mlp/robots/v1  meta 0.893  best robs 0.881 (+0.012)  rankavg 0.863  nAURC meta 0.164 vs best single 0.180  | G3 vs robs +0.012 auroc_pass=False naurc_pass=True
square    chosen mlp/robots/v2_no_act_dist  meta 0.869  best ens_contrast 0.841 (+0.027)  rankavg 0.846  nAURC meta 0.202 vs best single 0.229  | G3 vs rankavg +0.022 auroc_pass=False naurc_pass=True
```

Seed-0 only: logs/meta_robot_s0_6task.log (AUROC 0/6, nAURC 5/6). Per-score table: results/robot_table_s012.md.
