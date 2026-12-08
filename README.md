# How much of a brain volume change is the scanner?

Software can turn a brain MRI scan into volumes of brain structures. These numbers also change when nothing in the brain has changed: on another scanner, with another protocol, or when the person moves. This repository holds two studies of that problem.

| | MIDL 2026 | MIDL 2027 |
|---|---|---|
| Question | How reproducible are segmentation pipelines across scanners? | How large is each source of error, and do the parts add up on new data? |
| Status | [Published](https://proceedings.mlr.press/v315/kondrateva26a.html) | Draft in progress; results so far are exploratory |
| Paper source | [`midl2026/midl26_18.tex`](midl2026/midl26_18.tex), `midl2026/midl26_18.bib` | [`midl2027/midl27.tex`](midl2027/midl27.tex), `midl2027/extension.bib` |

## What is where

| Path | Content |
|---|---|
| `midl2027/` | MIDL 2027 paper and its figures |
| `analysis/` | Analysis scripts for the MIDL 2027 paper ([notes on the skull measure](analysis/README.md)) |
| `tests/` | Tests of the analysis code on synthetic data |
| [`docs/PREREGISTRATION_extension.md`](docs/PREREGISTRATION_extension.md) | Research questions, measures and decision rules of the MIDL 2027 study (draft) |
| `midl2026/` | MIDL 2026 paper (`midl26_18.tex`, `midl26_18.bib`, `images/`), its camera-ready package (`camera_ready_fullpaper/`), template variants (`midl-fullpaper.tex`, `midl-shortpaper.tex`, `hacks/`, `Makefile`) and `NEXT_STEPS.md`. The tag `midl2026-camera-ready` marks the camera-ready state at the old root paths. Build from inside `midl2026/` with the repository root on `TEXINPUTS` (for `midl.cls`) |
| `midl.cls`, `orcid.png` | MIDL LaTeX class, used by both papers |
| `FUTURE_WORK.md` | Notes written after the MIDL 2026 acceptance |

## Data

No imaging data is included, and this repository grants no rights to third-party data. Get each dataset from its provider and follow its terms.

| Dataset | Access |
|---|---|
| MR-ART (`ds004173`), ON-Harmony, MyConnectome, Maclaren test-retest, Traveling Human Phantom | OpenNeuro, CC0 |
| M4Raw | Zenodo, CC BY 4.0 |
| SIMON | International Neuroimaging Data-Sharing Initiative, CC BY-SA 4.0 |
| SRPBS traveling subjects | Agreement with the provider (ATR); no redistribution |
| ADNI | ADNI Data Use Agreement; no redistribution. Planned, no results yet |

## Run

Tests (Python 3.11, numpy, scipy, pandas, matplotlib, nibabel, SimpleITK, pytest):

```
python -m pytest -q tests
```

MIDL 2027 paper, from the repository root:

```
latexmk -pdf midl2027/midl27.tex
```

The analysis scripts take their inputs as required arguments. The code of the MIDL 2026 paper is linked from that paper: [brain-mri-segmentation](https://github.com/kondratevakate/brain-mri-segmentation).

## Template license

The LaTeX template material is subject to the [LaTeX Project Public License](http://www.ctan.org/license/lppl1.3).
