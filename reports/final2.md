| task | MetaCFR-S | oracle best | margin | ens_contrast | act_dist | nAURC pass | p_Holm vs best | p_Holm vs ens |
|---|---|---|---|---|---|---|---|---|
| can | 0.881 | contrast_norm 0.849 | +0.032 | 0.838 | 0.712 | True | 6.07e-06 | 8.33e-11 |
| lift | 0.852 | ens_contrast 0.796 | +0.056 | 0.796 | 0.647 | True | 6.93e-10 | 5.54e-10 |
| liftpeg | 0.827 | rankavg 0.791 | +0.036 | 0.788 | 0.644 | True | 3.98e-07 | 5.15e-06 |
| pokecube | 0.862 | ens_contrast 0.837 | +0.025 | 0.837 | 0.699 | True | 3e-08 | 1.5e-08 |
| pullcube | 0.909 | robs 0.874 | +0.035 | 0.872 | 0.637 | True | 2.58e-10 | 5.37e-10 |
| square | 0.869 | rankavg 0.848 | +0.021 | 0.839 | 0.646 | True | 2.42e-07 | 1.34e-08 |

PRIMARY: margin >= 0.03 on 4/6, nAURC lower on 6/6 -> PASS
G4 (vs oracle best, Holm 0.05): significantly positive 6/6, significantly negative 0/6 -> PASS
| task | MetaCFR-S | oracle best | margin | ens_contrast | act_dist | nAURC pass | p_Holm vs best | p_Holm vs ens |
|---|---|---|---|---|---|---|---|---|
| can | 0.866 | contrast_norm 0.849 | +0.017 | 0.838 | 0.712 | True | 0.00395 | 7.05e-10 |
| lift | 0.850 | ens_contrast 0.796 | +0.054 | 0.796 | 0.647 | True | 8.01e-10 | 7.05e-10 |
| liftpeg | 0.818 | rankavg 0.791 | +0.027 | 0.788 | 0.644 | True | 1.11e-05 | 2.64e-06 |
| pokecube | 0.865 | ens_contrast 0.837 | +0.028 | 0.837 | 0.699 | True | 5.78e-09 | 2.31e-09 |
| pullcube | 0.902 | robs 0.874 | +0.028 | 0.872 | 0.637 | True | 1.94e-08 | 1.84e-09 |
| square | 0.859 | rankavg 0.848 | +0.012 | 0.839 | 0.646 | True | 1.24e-05 | 9.64e-10 |

PRIMARY: margin >= 0.03 on 1/6, nAURC lower on 6/6 -> FAIL
G4 (vs oracle best, Holm 0.05): significantly positive 6/6, significantly negative 0/6 -> PASS
(C1) selective OPE error, mean over tasks: none 0.289  ens_contrast 0.238  gh_abs 0.208  metacfr 0.242  dec 0.198  oracle 0.137
  can       none 0.408  ens_contrast 0.340  gh_abs 0.237  metacfr 0.337  dec 0.243  oracle 0.215
  lift      none 0.273  ens_contrast 0.232  gh_abs 0.180  metacfr 0.230  dec 0.203  oracle 0.116
  liftpeg   none 0.127  ens_contrast 0.116  gh_abs 0.138  metacfr 0.112  dec 0.124  oracle 0.051
  pokecube  none 0.350  ens_contrast 0.318  gh_abs 0.330  metacfr 0.324  dec 0.301  oracle 0.173
  pullcube  none 0.120  ens_contrast 0.083  gh_abs 0.123  metacfr 0.081  dec 0.082  oracle 0.042
  square    none 0.454  ens_contrast 0.341  gh_abs 0.241  metacfr 0.366  dec 0.238  oracle 0.224
  decision-aware lower than ens_contrast on 5/6 -> C1 PASS
(C2) decision-error AUROC, decision-aware vs best single (reported):
  can       dec 0.858  best gh_abs 0.837  margin +0.021  p_holm 5.2e-08
  lift      dec 0.876  best gh_abs 0.887  margin -0.012  p_holm 0.00071
  liftpeg   dec 0.720  best robs 0.713  margin +0.007  p_holm 0.22
  pokecube  dec 0.774  best ens_contrast 0.736  margin +0.038  p_holm 5.4e-07
  pullcube  dec 0.770  best ens_contrast 0.748  margin +0.021  p_holm 2.8e-06
  square    dec 0.876  best gh_abs 0.843  margin +0.033  p_holm 3.3e-09
