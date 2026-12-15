"""Resumable launcher: runs each command whose (tag, mech, policy, p, seed, backend) has no line yet in its --out jsonl.
Usage: python scripts/launch.py CMDFILE --procs_per_gpu 4 --gpus 0 1 2 3 [--cpu_threads 2]
Each line of CMDFILE is a full argument list for code/cfrisk_synth.py (without the python executable)."""
import argparse, json, os, shlex, subprocess, sys, time, itertools
ap = argparse.ArgumentParser(); ap.add_argument("cmdfile"); ap.add_argument("--procs_per_gpu", type=int, default=4)
ap.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3"]); ap.add_argument("--cpu_threads", type=int, default=2)
a = ap.parse_args()
PY = os.path.expanduser("~/.conda/envs/qcpu/bin/python")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from cfrisk_synth import mech_name
def key(ns): return (ns.tag, mech_name(ns), ns.policy, ns.p, ns.seed, ns.backend)
def parse(argv):
    import cfrisk_synth, argparse as _a
    # reuse the script's parser by calling main()'s parser construction: cheap re-implementation via parse_known_args
    p = _a.ArgumentParser(); [p.add_argument(x) for x in []]
    return argv
import importlib, types
src = open(os.path.join(os.path.dirname(__file__), "..", "code", "cfrisk_synth.py")).read()
pstart = src.index("    ap = argparse.ArgumentParser()\n    ap.add_argument(\"--d\""); pend = src.index("    a = ap.parse_args()", pstart)
ns_code = "import argparse\ndef make():\n" + src[pstart:pend] + "    return ap\n"
mod = types.ModuleType("p"); exec(ns_code, mod.__dict__); parser = mod.make()
lines = [l.strip() for l in open(a.cmdfile) if l.strip() and not l.startswith("#")]
todo = []
for l in lines:
    ns = parser.parse_args(shlex.split(l))
    done = set()
    if os.path.exists(ns.out):
        for r in open(ns.out):
            try:
                j = json.loads(r); done.add(key(argparse.Namespace(**j["args"])))
            except Exception: pass
    if key(ns) not in done: todo.append(l)
print(f"{len(lines)} commands, {len(todo)} to run", flush=True)
slots = [g for g in a.gpus for _ in range(a.procs_per_gpu)]
running = {}
env0 = dict(os.environ, OMP_NUM_THREADS=str(a.cpu_threads), OPENBLAS_NUM_THREADS=str(a.cpu_threads), MKL_NUM_THREADS=str(a.cpu_threads))
os.makedirs("logs/runs", exist_ok=True)
t0 = time.time(); n_done = 0
while todo or running:
    free = [s for s in range(len(slots)) if s not in running]
    while free and todo:
        s = free.pop(); l = todo.pop(0)
        log = open(f"logs/runs/{abs(hash(l)) % 10**10}.log", "w")
        running[s] = (subprocess.Popen([PY, "code/cfrisk_synth.py"] + shlex.split(l), stdout=log, stderr=subprocess.STDOUT,
                                       env=dict(env0, CUDA_VISIBLE_DEVICES=slots[s])), l)
    time.sleep(2)
    for s in list(running):
        p, l = running[s]
        if p.poll() is not None:
            n_done += 1
            if p.returncode != 0: print(f"FAILED rc={p.returncode}: {l}", flush=True)
            del running[s]
            print(f"[{time.time()-t0:.0f}s] {n_done} finished", flush=True)
print("all done", flush=True)
