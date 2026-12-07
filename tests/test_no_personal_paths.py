"""Regression checks for a public repository: no personal local paths in tracked
files, and scripts that read local data require the location explicitly."""
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Personal local storage roots that must never ship in tracked files. The public
# GitHub account name in repository URLs is intended and is not matched.
FORBIDDEN = re.compile(r"(?i)(YandexDisk[\\/]|C:[\\/]+Users[\\/]+kondr|/home/kate/)")


def tracked_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout
    return [REPO / f for f in out.splitlines() if f]


def test_no_personal_paths_in_tracked_text_files():
    offenders = []
    for path in tracked_files():
        if path.resolve() == Path(__file__).resolve():
            continue
        if path.suffix.lower() not in {".py", ".sh", ".md", ".txt", ".tex", ".yml", ".yaml", ".json", ".toml", ".cfg"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if FORBIDDEN.search(line):
                offenders.append(f"{path.relative_to(REPO)}:{i}")
    assert not offenders, "personal local paths in tracked files: " + ", ".join(offenders)


def test_table10_requires_subjects_dir(monkeypatch):
    env = {k: v for k, v in __import__("os").environ.items() if k != "SUBJECTS_DIR"}
    res = subprocess.run(
        [sys.executable, "-I", str(REPO / "docs" / "table10_longitudinal_cv.py")],
        capture_output=True, text=True, env=env,
    )
    assert res.returncode == 2
    assert "usage" in res.stderr
