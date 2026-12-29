"""Deterministic workspace manifests and link-safe snapshot/reset operations."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from pathlib import Path
from typing import Any

DEFAULT_EXCLUDE_DIRS = (".git", "__pycache__", ".pytest_cache", ".ark")
DEFAULT_EXCLUDE_FILES = (".ark_workspace.json",)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_reparse_or_link(path: str | os.PathLike[str]) -> bool:
    """Detect POSIX symlinks and Windows links/junctions without following them."""
    try:
        if os.path.islink(path):
            return True
        info = os.lstat(path)
        attributes = getattr(info, "st_file_attributes", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        return bool(attributes & reparse_flag)
    except OSError:
        return False


def workspace_manifest(
    root: str | os.PathLike[str],
    exclude_dirs: tuple[str, ...] = DEFAULT_EXCLUDE_DIRS,
    exclude_files: tuple[str, ...] = DEFAULT_EXCLUDE_FILES,
) -> dict:
    """Hash regular files below root using sorted POSIX-relative paths."""
    base = Path(root)
    manifest: dict[str, dict[str, Any]] = {}
    excluded = set(exclude_dirs)
    excluded_files = set(exclude_files)
    for current, dirs, files in os.walk(base, followlinks=False):
        dirs[:] = sorted(
            name
            for name in dirs
            if name not in excluded and not is_reparse_or_link(os.path.join(current, name))
        )
        for name in sorted(files):
            if name in excluded_files:
                continue
            full = os.path.join(current, name)
            if is_reparse_or_link(full):
                continue
            try:
                info = os.stat(full, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    continue
                relative = Path(full).relative_to(base).as_posix()
                manifest[relative] = {"sha256": sha256_file(full), "size": info.st_size}
            except OSError:
                continue
    return manifest


def manifest_hash(manifest: dict) -> str:
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def diff_manifests(before: dict, after: dict) -> dict:
    created = [
        {"path": path, "sha256": after[path]["sha256"]}
        for path in sorted(set(after) - set(before))
    ]
    modified = [
        {
            "path": path,
            "before_sha256": before[path]["sha256"],
            "after_sha256": after[path]["sha256"],
        }
        for path in sorted(set(before) & set(after))
        if before[path].get("sha256") != after[path].get("sha256")
    ]
    deleted = [{"path": path} for path in sorted(set(before) - set(after))]
    return {"created": created, "modified": modified, "deleted": deleted}


def _assert_no_links(root: Path) -> None:
    if root.exists() and is_reparse_or_link(root):
        raise ValueError(f"snapshot source must not be a link or reparse point: {root}")
    for current, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            candidate = os.path.join(current, name)
            if is_reparse_or_link(candidate):
                raise ValueError(f"snapshot source contains a link or reparse point: {candidate}")


def snapshot_workspace(src_dir: str | os.PathLike[str], task_dir: str | os.PathLike[str]) -> dict:
    """Copy a regular-file-only workspace into a task snapshot."""
    source = Path(src_dir)
    task = Path(task_dir)
    if not source.is_dir():
        raise ValueError(f"snapshot source is not a directory: {source}")
    _assert_no_links(source)
    manifest = workspace_manifest(source)
    snapshot = task / "snapshot"
    if snapshot.exists():
        if snapshot.resolve() == source.resolve() or source.resolve() in snapshot.resolve().parents:
            raise ValueError("snapshot destination overlaps snapshot source directory")
        _clean_workspace_bottom_up(snapshot)
    snapshot.mkdir(parents=True, exist_ok=True)
    for relative in manifest:
        source_file = source / Path(relative)
        destination = snapshot / Path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_file, destination)
    mh = manifest_hash(manifest)
    result = {"files": manifest, "snapshot_sha256": mh}
    (task / "snapshot.manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def _is_root(path: Path) -> bool:
    return path.parent == path


def _clean_workspace_bottom_up(work_dir: Path) -> None:
    """Remove contents without EVER descending into symlinks or NTFS junctions.

    Explicit DFS over os.scandir(follow_symlinks=False): any entry for which
    is_reparse_or_link() is True is unlinked/rmdir'd as an entry itself and NEVER
    pushed onto the traversal stack. On Windows, os.path.islink() is False for NTFS
    junctions, and os.rmdir() on a junction removes only the junction reparse point,
    never the target directory's contents.
    """
    root = Path(work_dir)
    stack: list[Path] = [root]
    post_order: list[Path] = []
    while stack:
        current = stack.pop()
        post_order.append(current)
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            candidate = Path(entry.path)
            try:
                if is_reparse_or_link(candidate):
                    try:
                        if os.path.islink(candidate):
                            os.unlink(candidate)
                        else:
                            os.rmdir(candidate)
                    except OSError:
                        if os.path.lexists(candidate):
                            os.unlink(candidate)
                elif entry.is_dir(follow_symlinks=False):
                    stack.append(candidate)
                else:
                    try:
                        os.unlink(candidate)
                    except PermissionError:
                        os.chmod(candidate, 0o600)
                        os.unlink(candidate)
            except FileNotFoundError:
                continue
    for candidate in reversed(post_order):
        if candidate != root and not is_reparse_or_link(candidate):
            try:
                os.rmdir(candidate)
            except OSError:
                pass


def reset_workspace(
    task_dir: str | os.PathLike[str],
    work_dir: str | os.PathLike[str],
    force_non_ark_dir: bool = False,
) -> dict:
    """Restore a task snapshot after applying strict destructive-operation guards."""
    task = Path(task_dir).resolve()
    work = Path(work_dir).resolve()
    snapshot = task / "snapshot"
    if _is_root(work):
        raise ValueError("refusing to clean a filesystem or drive root")
    if work == Path.home().resolve():
        raise ValueError("refusing to clean the user home directory")
    if work in {task, snapshot.resolve()}:
        raise ValueError("refusing to clean the task or snapshot directory")
    if work in task.parents:
        raise ValueError("refusing to clean an ancestor of the task directory")
    if ".agents" in [part.lower() for part in work.parts]:
        raise ValueError("refusing to clean a .agents directory")

    if not snapshot.is_dir():
        raise ValueError(f"task snapshot directory missing: {snapshot}")
    manifest = workspace_manifest(snapshot)
    mh = manifest_hash(manifest)
    manifest_pin_path = task / "snapshot.manifest.json"
    if manifest_pin_path.exists():
        pin_data = json.loads(manifest_pin_path.read_text(encoding="utf-8-sig"))
        expected_mh = pin_data.get("snapshot_sha256") if isinstance(pin_data, dict) else None
        if expected_mh and expected_mh != mh:
            raise ValueError(
                f"snapshot integrity mismatch: snapshot_sha256 {mh} != snapshot.manifest.json {expected_mh}"
            )

    if work.exists() and not work.is_dir():
        raise ValueError("workspace exists but is not a directory")
    if work.exists() and any(work.iterdir()):
        if not (work / ".ark_workspace.json").exists() and not force_non_ark_dir:
            raise ValueError("refusing to clean non-ARK directory")
        _clean_workspace_bottom_up(work)
    work.mkdir(parents=True, exist_ok=True)

    for relative in manifest:
        source = snapshot / Path(relative)
        if is_reparse_or_link(source):
            continue
        destination = work / Path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    task_json: dict = {}
    task_path = task / "task.json"
    if task_path.exists():
        loaded = json.loads(task_path.read_text(encoding="utf-8-sig"))
        if isinstance(loaded, dict):
            task_json = loaded
    marker = {
        "task_id": task_json.get("task_id", task.name),
        "snapshot_sha256": mh,
        "created_by": "agent-replay-kit",
    }
    (work / ".ark_workspace.json").write_text(
        json.dumps(marker, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "workspace": str(work),
        "files_restored": len(manifest),
        "snapshot_sha256": mh,
    }
