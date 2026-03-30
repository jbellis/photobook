from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType


_NATIVE_MODULE: ModuleType | None = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _artifact_path(profile: str) -> Path:
    ext = {
        "linux": ".so",
        "darwin": ".dylib",
        "win32": ".pyd",
    }.get(sys.platform, ".so")
    prefix = "" if sys.platform == "win32" else "lib"
    return _repo_root() / "target" / profile / f"{prefix}photobook_rust_solver{ext}"


def _source_mtime() -> float:
    root = _repo_root()
    mtimes = [(root / "Cargo.toml").stat().st_mtime]
    for path in (root / "src").rglob("*.rs"):
        mtimes.append(path.stat().st_mtime)
    return max(mtimes)


def _build_native(profile: str) -> Path:
    root = _repo_root()
    cmd = ["cargo", "build", "--manifest-path", str(root / "Cargo.toml")]
    if profile == "release":
        cmd.append("--release")
    elif profile != "debug":
        cmd.extend(["--profile", profile])
    subprocess.run(
        cmd,
        cwd=root,
        check=True,
    )
    artifact = _artifact_path(profile)
    if not artifact.exists():
        raise RuntimeError(f"Rust solver artifact not found after build: {artifact}")
    return artifact


def load_native_module() -> ModuleType:
    global _NATIVE_MODULE
    if _NATIVE_MODULE is not None:
        return _NATIVE_MODULE

    profile = os.environ.get("PHOTOBOOK_RUST_PROFILE", "debug")
    if profile not in {"debug", "release", "profiling"}:
        profile = "debug"

    artifact = _artifact_path(profile)
    if not artifact.exists() or artifact.stat().st_mtime < _source_mtime():
        artifact = _build_native(profile)

    spec = importlib.util.spec_from_file_location("photobook._rust_solver", artifact)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {artifact}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _NATIVE_MODULE = module
    return module
