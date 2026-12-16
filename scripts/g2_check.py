"""G2 verdict per PROTOCOL_G2.md: pooled 4 families per seed, mean over seeds 0-2; 2a share>=0.5, 2b mean e_rr<mean e_oi;
task passes if both; gate passes if >=3/6 tasks. Uses the last robot_eval line per (task, seed)."""
import json, numpy as np
last = {}
for l in open("results/robot_eval.jsonl"):
    r = json.loads(l); last[(r["task"], r["seed"])] = r
tasks = ["lift", "can", "square", "pullcube", "pokecube", "liftpeg"]; npass = 0; out = {}
print("| task | share s0/s1/s2 | mean share | 2a | RR s0/s1/s2 | OI s0/s1/s2 | mean RR | mean OI | 2b | task |")
print("|---|---|---|---|---|---|---|---|---|---|")
for t in tasks:
    P = [last[(t, s)]["result"]["g2_pooled"] for s in (0, 1, 2)]
    sh = [p["share_err_top20"] for p in P]; rr = [p["mean_e_rr"] for p in P]; oi = [p["mean_e_oi"] for p in P]
    a = np.mean(sh) >= 0.5; b = np.mean(rr) < np.mean(oi); ok = a and b; npass += ok
    out[t] = dict(share=float(np.mean(sh)), rr=float(np.mean(rr)), oi=float(np.mean(oi)), c2a=bool(a), c2b=bool(b), pass_=bool(ok))
    f = lambda v: "/".join(f"{x:.2f}" for x in v)
    print(f"| {t} | {f(sh)} | {np.mean(sh):.3f} | {'pass' if a else 'FAIL'} | {f(rr)} | {f(oi)} | {np.mean(rr):.2f} | {np.mean(oi):.2f} | {'pass' if b else 'FAIL'} | {'PASS' if ok else 'FAIL'} |")
print(f"\nG2 criterion 2: {npass}/6 tasks pass -> {'PASS' if npass >= 3 else 'FAIL'}")
import sys, time, subprocess
if "--log" in sys.argv:
    sys.path.insert(0, "code"); from provenance import git_info
    with open("results/g2.jsonl", "a") as fh:
        fh.write(json.dumps(dict(exp="g2", time=time.strftime("%F %T"), tasks=out, n_pass=int(npass), gate=bool(npass >= 3), **git_info())) + "\n")
