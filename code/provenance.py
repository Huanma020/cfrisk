"""Git provenance for result lines: commit of ~/cfrisk HEAD and whether the working tree differs from it."""
import os, subprocess
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def git_info():
    try:
        h = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, timeout=10).stdout.strip() != ""
        return {"git": h or None, "git_dirty": dirty if h else None}
    except Exception:
        return {"git": None, "git_dirty": None}
