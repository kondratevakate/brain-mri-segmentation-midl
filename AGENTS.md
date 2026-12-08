# Guide for coding agents

Start with [`README.md`](README.md): it has the repository map and the analysis scripts grouped by topic.

## Finding things

- Every analysis script starts with a one-line docstring. List them: `grep -h -m1 '^"""' analysis/*.py`.
- Research questions RQ1 to RQ5, measures and decision rules: [`docs/PREREGISTRATION_extension.md`](docs/PREREGISTRATION_extension.md). Frozen versions are git tags (`git tag -l 'prereg-*'`).
- Numbers in the MIDL 2027 paper come from `analysis/budget_sources_v2.py` and the figure scripts named in the README. Before changing a number in `midl2027/midl27.tex`, find the script and table it comes from.
- The MIDL 2026 paper lives in `midl2026/`; the tag `midl2026-camera-ready` is its frozen state. Do not edit the camera-ready files.

## Rules

- No imaging data and no personal local paths in tracked files. `tests/test_no_personal_paths.py` checks this. Scripts take data locations as required arguments.
- The Traveling Human Phantom is the held-out dataset for RQ5. Do not open or summarize its volumes before the preregistered confirmatory test.
- SRPBS and ADNI data must not be redistributed, and not sent to third-party services.
- Text in files, code and commits is in English.

## Build and test

```
python -m pytest -q tests
latexmk -pdf midl2027/midl27.tex
```

The MIDL 2026 camera-ready builds from `midl2026/camera_ready_fullpaper/` with `latexmk -pdf midl26_18.tex`.
