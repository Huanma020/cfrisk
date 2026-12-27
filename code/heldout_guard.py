"""Held-out seed guards.
Seeds 20-29 (PROTOCOL_FINAL, used once): only with CFRISK_HELDOUT=1 and code equal to tag `final-protocol-2`.
Seeds 30-39 (second held-out set, approved by huan 2026-12-18): data generation (data/collect.py, data/queries.py)
with CFRISK_HELDOUT2=1; everything else (world models, features, scoring) only with CFRISK_HELDOUT2=1 and code equal
to tag `final-protocol-3`, which is created only after PROTOCOL_FINAL2.md is written.
Seeds 40-49 (third held-out set, A32): data generation with CFRISK_HELDOUT3=1; everything else only with
CFRISK_HELDOUT3=1 and code equal to tag `final-protocol-4`, created only after PROTOCOL_FINAL3.md is written.
Seeds 50-59 (fourth held-out set): everything, including data generation, only with CFRISK_HELDOUT4=1 and code equal
to tag `final-protocol-6` (PROTOCOL_FINAL4.md)."""
import os, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = ["code", "data", "envs", "features", "models", "detect", "scripts", "truth"]


def _tag_ok(tag):
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "-q", "--verify", f"refs/tags/{tag}"], capture_output=True)
    assert r.returncode == 0, f"held-out seed: tag {tag} missing"
    d = subprocess.run(["git", "-C", ROOT, "diff", "--quiet", tag, "--"] + CODE)
    assert d.returncode == 0, f"held-out seed: code differs from tag {tag}"


def _tag_any(tags):
    for t in tags:
        try: _tag_ok(t); return
        except AssertionError: pass
    raise AssertionError(f"held-out seed: code equals none of the tags {tags}")


def check(seed, data_only=False):
    if 20 <= seed <= 29:
        assert os.environ.get("CFRISK_HELDOUT") == "1", "held-out seed: set CFRISK_HELDOUT=1 (only after the final-protocol tag)"
        _tag_ok("final-protocol-2")
    elif 30 <= seed <= 39:
        assert os.environ.get("CFRISK_HELDOUT2") == "1", "held-out seed 30-39: set CFRISK_HELDOUT2=1"
        if not data_only: _tag_ok("final-protocol-3")
    elif 40 <= seed <= 49:
        assert os.environ.get("CFRISK_HELDOUT3") == "1", "held-out seed 40-49: set CFRISK_HELDOUT3=1"
        if not data_only: _tag_any(["final-protocol-4", "final-protocol-5"])   # 5 = addendum F-H (A43)
    elif 50 <= seed <= 59:                                  # fourth held-out set (PROTOCOL_FINAL4, huan 2026-12-27), used once
        assert os.environ.get("CFRISK_HELDOUT4") == "1", "held-out seed 50-59: set CFRISK_HELDOUT4=1"
        _tag_ok("final-protocol-6")                         # data generation too: nothing on 50-59 before the tag (rule 1)
    elif seed >= 60:
        raise AssertionError("seeds >= 60 are reserved")
