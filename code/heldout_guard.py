"""Held-out seeds 20-29 may only be processed when CFRISK_HELDOUT=1 AND the code equals the git tag `final-protocol`
(PROTOCOL_FINAL.md). Otherwise any seed in 20-29 is refused."""
import os, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = ["code", "data", "envs", "features", "models", "detect", "scripts", "truth"]


def check(seed):
    if not (20 <= seed <= 29): return
    assert os.environ.get("CFRISK_HELDOUT") == "1", "held-out seed: set CFRISK_HELDOUT=1 (only after the final-protocol tag)"
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "-q", "--verify", "refs/tags/final-protocol"], capture_output=True)
    assert r.returncode == 0, "held-out seed: tag final-protocol missing"
    d = subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "final-protocol", "--"] + CODE)
    assert d.returncode == 0, "held-out seed: code differs from tag final-protocol"
