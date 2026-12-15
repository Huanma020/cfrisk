"""HANDOFF section 3 hard rule: features/ and detect/ must never import from truth/. Run: python tests/test_no_truth_import.py"""
import os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bad = []
for d in ("features", "detect"):
    for dp, _, fs in os.walk(os.path.join(ROOT, d)):
        for f in fs:
            if f.endswith(".py"):
                for i, line in enumerate(open(os.path.join(dp, f)), 1):
                    if re.search(r"^\s*(from\s+truth|import\s+truth)|truth\.|['\"]truth['\"]", line):
                        bad.append(f"{os.path.relpath(os.path.join(dp, f), ROOT)}:{i}: {line.strip()}")
if bad:
    print("FAIL: truth/ referenced from features/ or detect/:\n" + "\n".join(bad)); sys.exit(1)
print("ok: features/ and detect/ do not reference truth/")
