# Final held-out result (PROTOCOL_FINAL, tag final-protocol-2, seeds 20–29, run 2026-12-17)

Frozen MetaCFR-S = equal-weight rank average of C2 and C3v3; trained on dev seeds 0–9 of the other 5 evaluation tasks
(+ the held-out task's own factual proxy events for C2). Pipeline 06:15–17:46, scoring 18:37.

## Primary criterion and G4

| task | MetaCFR-S | oracle best | margin | ens_contrast | act_dist | nAURC pass | p_Holm vs best | p_Holm vs ens |
|---|---|---|---|---|---|---|---|---|
| can | 0.886 | rankavg 0.854 | +0.032 | 0.844 | 0.710 | True | 1.51e-08 | 4.65e-09 |
| lift | 0.852 | ens_contrast 0.797 | +0.055 | 0.797 | 0.642 | True | 4.83e-10 | 4.83e-10 |
| liftpeg | 0.825 | rankavg 0.786 | +0.039 | 0.784 | 0.651 | True | 2.67e-10 | 2.83e-08 |
| pokecube | 0.859 | ens_contrast 0.835 | +0.024 | 0.835 | 0.697 | True | 3.5e-07 | 3.5e-07 |
| pullcube | 0.910 | robs 0.874 | +0.035 | 0.873 | 0.637 | True | 1.69e-08 | 9.75e-11 |
| square | 0.869 | rankavg 0.850 | +0.019 | 0.840 | 0.652 | True | 5.14e-08 | 1.81e-09 |

PRIMARY: margin >= 0.03 on 4/6, nAURC lower on 6/6 -> PASS
G4 (vs oracle best, Holm 0.05): significantly positive 6/6, significantly negative 0/6 -> PASS

## Fair baselines (AUROC, top-20% event error, mean over 10 seeds × 4 families)

train-selected = the single score with the best mean AUROC on the other 5 tasks' dev seeds 0–9 (no held-out labels).

| task | act_dist | ens_contrast | train-selected | oracle best | MetaCFR-S |
|---|---|---|---|---|---|
| can | 0.710 | 0.844 | ens_contrast 0.844 | 0.854 | **0.886** |
| lift | 0.642 | 0.797 | rankavg 0.789 | 0.797 | **0.852** |
| liftpeg | 0.651 | 0.784 | ens_contrast 0.784 | 0.786 | **0.825** |
| pokecube | 0.697 | 0.835 | rankavg 0.827 | 0.835 | **0.859** |
| pullcube | 0.637 | 0.873 | rankavg 0.864 | 0.874 | **0.910** |
| square | 0.652 | 0.840 | ens_contrast 0.840 | 0.850 | **0.869** |
| **mean** | 0.665 | 0.829 | 0.825 | 0.833 | **0.867** |

Members alone on the held-out seeds: C2 mean margin +0.0281 (2/6), C3v3 +0.0298 (3/6) (the log label 'tune/s0' is a cosmetic default of meta_dev.py).
