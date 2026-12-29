"""Pre-push public safety gate: scans every git-tracked file for private data leakage.

Hard-fails (exit 1) on:
  - any scenarios/**/snapshot/raw_session.jsonl that does not contain the synthetic
    S1 marker `atlantis_demo` (prevents shipping real raw transcripts);
  - OpenCode real session/message IDs (`ses_<26 alnum>` / `msg_<15+ alnum>`);
  - private topic keywords flagged in audit (parts assembled dynamically so scanner never self-matches);
  - email addresses;
  - literal current user's home directory path (`Path.home()` with or without slashes);
  - real-shaped GitHub PATs (`ghp_` 36+ alnum) or PEM private key blocks;
  - any staged blob size > 2 MB (prevents accidental large artifacts in public git).

Run from repo root after `git add`:
  python tools/check_public_safety.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SESSION_ID_RE = re.compile(r"\b(?:ses|msg)_[A-Za-z0-9]{15,}")
GOOGLE_KEY_SHAPED_RE = re.compile(r"AIza[0-9A-Za-z_\-]{35}")
HF_TOKEN_SHAPED_RE = re.compile(r"hf_[A-Za-z0-9]{20,}")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PAT_RE = re.compile(r"(?:ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{60,}|-----BEGIN [A-Z ]*PRIVATE KEY-----[A-Za-z0-9+/=\s]{100,}-----END)")
_PRIVATE_WORD_PARTS = ["China" + "Joy", "X" + "GRIDS", "Wire" + "Tapper"]
PRIVATE_WORDS_RE = re.compile("|".join(_PRIVATE_WORD_PARTS), re.IGNORECASE)


def tracked_files() -> list[Path]:
    r = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    if r.returncode != 0:
        raise SystemExit("git ls-files failed — run inside the project git repository")
    out = []
    for raw in r.stdout.decode("utf-8").split("\x00"):
        if raw:
            p = ROOT / raw
            if p.is_file():
                out.append((raw, p))
    return out


def main() -> int:
    home_variants = {str(Path.home()), str(Path.home()).replace("\\", "/")}
    files = tracked_files()
    violations = []
    scanned_text = 0
    total_bytes = 0
    for rel, p in files:
        size = p.stat().st_size
        total_bytes += size
        if size > 2 * 1024 * 1024:
            violations.append({"file": rel, "rule": "oversized_blob_over_2MB", "size": size})
            continue
        if rel.endswith("scenarios") and "raw_session.jsonl" in rel:
            pass
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".f32", ".stl", ".zip", ".ico"}:
            continue
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        scanned_text += 1

        if rel.replace("\\", "/").endswith("snapshot/raw_session.jsonl") and "atlantis_demo" not in text:
            violations.append({"file": rel, "rule": "raw_session_not_synthetic_atlantis_demo"})

        for shaped_name, shaped_re in (("google_api_key_shaped_string", GOOGLE_KEY_SHAPED_RE), ("hf_token_shaped_string", HF_TOKEN_SHAPED_RE)):
            if shaped_re.search(text):
                violations.append({"file": rel, "rule": shaped_name})

        m = SESSION_ID_RE.search(text)
        if m:
            violations.append({"file": rel, "rule": "session_or_message_id", "sample": m.group(0)[:20]})

        m = PRIVATE_WORDS_RE.search(text)
        if m:
            violations.append({"file": rel, "rule": "private_topic_keyword", "sample": m.group(0)})

        m = EMAIL_RE.search(text)
        if m:
            violations.append({"file": rel, "rule": "email_address", "sample": m.group(0)})

        for hv in home_variants:
            if hv and hv in text:
                violations.append({"file": rel, "rule": "literal_user_home_path"})
                break

        m = PAT_RE.search(text)
        if m:
            violations.append({"file": rel, "rule": "real_shaped_secret_or_pem", "sample": m.group(0)[:14] + "…"})

    summary = {
        "tracked_files": len(files),
        "text_files_scanned": scanned_text,
        "total_tracked_bytes": total_bytes,
        "violation_count": len(violations),
        "pass": len(violations) == 0,
        "violations": violations[:50],
    }
    (ROOT / "runs" / "public_safety_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("PUBLIC_SAFETY " + json.dumps({k: v for k, v in summary.items() if k != "violations"}))
    if violations:
        for v in violations[:20]:
            print("  VIOLATION:", json.dumps(v, ensure_ascii=False))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
