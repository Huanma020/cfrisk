# G3 protocol amendment (2026-12-15, written before the 6-task / multi-seed MetaCFR result)

Decision by huan (2026-12-15): the hand-built combined score `rankavg` (sum of within-system ranks of ens_contrast,
contrast_norm and ilo_coord) joins the must-beat list of G3.

G3 (dev seeds 0–9, unchanged otherwise): pass if MetaCFR beats the BEST of {act_dist, contrast_norm, ens_contrast,
ens_pred, knn, sig2_ap, robs, ilo_scalar, ilo_coord, rankavg} by >= 0.03 AUROC (top-20% event error) on >= 4/6 tasks
AND has lower nAURC than that same best score on >= 4/6 tasks.

Disclosure: before this amendment, partial seed-0 leave-one-task-out results on 4 tasks (lift, can, square, pullcube)
had been seen (logs/meta_robot_partial*.log). There MetaCFR was 0.006–0.042 above rankavg, and rankavg was never the
best single score, so the amendment can only make the gate harder; it was not chosen to make it pass.
v2 robot features (velocity proxy etc., M7) are excluded from the must-beat list as single scores, since they were
added later; adding them would only matter if one of them were best (none is, on seed 0).
