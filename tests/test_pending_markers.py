"""Red \\pending{...} placeholders in the MIDL 2027 paper (midl2027/midl27.tex).

The macro \\pending marks results that are not computed yet (preliminary values or "[pending]").

- test_list_pending_markers always passes and prints every use as file:line, so a normal
  `python -m pytest -q tests -s` run shows what is still open.
- test_no_pending_markers_in_final fails while any use remains. It is skipped unless the
  environment variable MIDL_FINAL=1 is set, so ordinary pre-commit runs pass and the final
  pre-submission check (`MIDL_FINAL=1 python -m pytest -q tests/test_pending_markers.py`) catches them.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

TEX = Path(__file__).resolve().parents[1] / "midl2027" / "midl27.tex"


def pending_uses(path: Path = TEX) -> list[str]:
    """Return 'file:line: text' for every \\pending{ use, the \\newcommand definition excluded."""
    hits = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if r"\newcommand{\pending}" in line or line.lstrip().startswith("%"):
            continue
        if re.search(r"\\pending\{", line):
            start = line.index(r"\pending{")
            hits.append(f"{path.relative_to(path.parents[1]).as_posix()}:{n}: {line[start:start + 90]}")
    return hits


def test_list_pending_markers():
    uses = pending_uses()
    print(f"\n{len(uses)} \\pending marker(s) in {TEX.name}:")
    for u in uses:
        print("  " + u)


@pytest.mark.skipif(os.environ.get("MIDL_FINAL") != "1", reason="set MIDL_FINAL=1 for the final check")
def test_no_pending_markers_in_final():
    uses = pending_uses()
    assert not uses, "pending results remain:\n" + "\n".join(uses)


def test_pending_uses_finds_markers_and_skips_definition(tmp_path):
    """Regression guard for the collector itself."""
    sub = tmp_path / "midl2027"
    sub.mkdir()
    f = sub / "x.tex"
    f.write_text("\\newcommand{\\pending}[1]{\\textcolor{red}{#1}}\n% \\pending{in a comment}\n"
                 "text \\pending{[pending]: a}\nplain\n", encoding="utf-8")
    uses = pending_uses(f)
    assert len(uses) == 1 and uses[0].startswith("midl2027/x.tex:3:")
