"""Build a self-contained ModelScope Studio bundle in deploy/dist/modelscope-studio.

Usage:
    python deploy/build_studio_bundle.py \
        [--github-url https://github.com/Hitchcock-Traveller/agent-replay-kit] \
        [--ms-repo-url https://modelscope.cn/models/HitchcockYYT/agent-replay-kit]

Copies:
  - studio template files (app.py, requirements.txt, README.md) with links injected
  - agent_replay_kit/*.py (vendored so the Studio works without reaching GitHub)
  - scenarios/*/tasks/* (task.json, snapshot/, expect.json, solutions/) — small fixtures only
  - docs/RESULTS.md -> RESULTS.md and docs/figures/*.png -> figures/
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def copy_tree_filtered(src: Path, dst: Path, exclude_names: set[str]) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.name in exclude_names:
            continue
        target = dst / item.name
        if item.is_symlink():
            continue
        if item.is_dir():
            copy_tree_filtered(item, target, exclude_names)
        else:
            shutil.copy2(item, target)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--github-url", default="https://github.com/Hitchcock-Traveller/agent-replay-kit")
    parser.add_argument("--ms-repo-url", default="https://modelscope.cn/models/HitchcockYYT/agent-replay-kit")
    parser.add_argument("--out", default=str(ROOT / "deploy" / "dist" / "modelscope-studio"))
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    src_dir = ROOT / "deploy" / "studio_src"
    for name in ("app.py", "requirements.txt", "README.md"):
        text = (src_dir / name).read_text(encoding="utf-8")
        text = text.replace("https://github.com/Hitchcock-Traveller/agent-replay-kit", args.github_url.rstrip("/"))
        text = text.replace("https://modelscope.cn/models/HitchcockYYT/agent-replay-kit", args.ms_repo_url.rstrip("/"))
        (out / name).write_text(text, encoding="utf-8", newline="\n")

    # Vendor the pure-stdlib package.
    copy_tree_filtered(
        ROOT / "agent_replay_kit",
        out / "agent_replay_kit",
        {"__pycache__", ".pytest_cache"},
    )

    # Copy task packages (skip snapshot.manifest.json? Keep it — small and useful).
    excl = {"__pycache__", ".pytest_cache"}
    task_count = 0
    for scenario_dir in sorted((ROOT / "scenarios").glob("*")):
        tasks_root = scenario_dir / "tasks"
        if not tasks_root.is_dir():
            continue
        for task_dir in sorted(tasks_root.iterdir()):
            if not (task_dir / "task.json").is_file():
                continue
            dst = out / "tasks" / scenario_dir.name / task_dir.name
            copy_tree_filtered(task_dir, dst, excl)
            task_count += 1

    results_md = ROOT / "docs" / "RESULTS.md"
    if results_md.is_file():
        shutil.copy2(results_md, out / "RESULTS.md")
    figs_out = out / "figures"
    figs_out.mkdir(exist_ok=True)
    for fig in sorted((ROOT / "docs" / "figures").glob("*.png")) if (ROOT / "docs" / "figures").is_dir() else []:
        shutil.copy2(fig, figs_out / fig.name)

    total_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"STUDIO_BUNDLE_OK path={out} tasks={task_count} bytes={total_bytes} ({total_bytes/1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
