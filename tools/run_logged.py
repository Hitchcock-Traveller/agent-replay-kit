"""Run a command, stream combined stdout/stderr to console and a UTF-8 log file.

Usage: python tools/run_logged.py <log_path> -- <cmd> [args...]
Exit code is the child process exit code. Never spawns PowerShell.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    argv = sys.argv[1:]
    if not argv or "--" not in argv:
        print("usage: run_logged.py <log_path> -- <cmd> [args...]", file=sys.stderr)
        return 2
    sep = argv.index("--")
    log_path = Path(argv[0])
    cmd = argv[sep + 1:]
    if not cmd:
        return 2
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    with open(log_path, "w", encoding="utf-8", newline="\n") as fh:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
            fh.flush()
    rc = proc.wait()
    print(f"[run_logged] exit_code={rc} log={log_path}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
