#!/usr/bin/env bash
# A89 step B: for each given CWM dataset whose three fits and population features exist: official numbers, alpha-beta dump,
# TwinPrior of the 240 state systems zero-shot. Skips datasets already in results/cwm_ab.jsonl. Run on rn05 (inside an srun step).
cd ~/cfrisk; B=/var/tmp/cfrisk/cwm; export CWM_OUTPUTS=$B/outputs HF_HOME=$B/hf HF_HUB_OFFLINE=1 TMPDIR=$B/tmp OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=${GPU:-0}; dumps=()
for d in "$@"; do grep -q "\"dataset\": \"$d\"" results/cwm_ab.jsonl 2>/dev/null && continue
  pd=$(cd $B/repo; $B/venv/bin/python -c "from cwm import registry; print(registry.dataset('$d')['population'])")
  [ -f $CWM_OUTPUTS/data/$pd/population/features/dinov2s_cls.pt ] && ls $CWM_OUTPUTS/fits/${d}_dinov2s_cls_h1_s{0,1,2}/fit.pt > /dev/null 2>&1 || { echo "not ready: $d"; continue; }
  ( cd $B/repo; $B/venv/bin/python ~/cfrisk/scripts/cwm_official.py $d 2>&1 | grep -a "^$d \|Error" ; $B/venv/bin/python ~/cfrisk/scripts/cwm_ab.py $d 2>&1 | grep -a "^$d \|Error\|error" ) && dumps+=($CWM_OUTPUTS/ab/${d}_dinov2s_cls.npz)
done
[ ${#dumps[@]} -gt 0 ] && CTX=1 CTXSEL=nn_logged_med,nn_logged_q90 CLIP=1 ~/envs/cfrisk-gbdt/bin/python scripts/cwm_prior.py "${dumps[@]}" 2>&1 | grep -a "^{\|Error" | ~/envs/cfrisk-gbdt/bin/python -c "
import sys, json
for l in sys.stdin:
    if not l.startswith('{'): print(l.strip()); continue
    r = json.loads(l); print(f\"{r['dump']:28s} {r['space']} zero-shot prior: R2_t model {r['R2_t']['model']:.3f} reuse {r['R2_t']['reuse']:.3f} prior {r['R2_t']['prior']:.3f} | prior-reuse CI [{r['prior_minus_reuse_R2t_ci'][0]:.3f},{r['prior_minus_reuse_R2t_ci'][1]:.3f}] | mean alpha {r['alpha_mean']:.2f} beta {r['beta_mean']:.2f} | outside source range: \" + ', '.join(f'{k} {v}' for k, v in r['outside_source_range'].items() if v > .2))"
