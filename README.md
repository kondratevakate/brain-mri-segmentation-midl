# Brain MRI morphometry across scanners: reproducibility (MIDL 2026) and an error budget (MIDL 2027)

Software such as FreeSurfer, FastSurfer and SynthSeg turns one T1-weighted brain MRI scan into volumes of brain structures (hippocampus, amygdala, cortex, ventricles). These volumes also change when nothing in the brain has changed: on another scanner, with another protocol, when the person moves, or with another segmenter. This repository holds two papers on how large that non-biological change is.

| | MIDL 2026 | MIDL 2027 |
|---|---|---|
| Title | Benchmarking the Reproducibility of Brain Tissue Segmentation Across MRI Scanners | An error budget for MRI brain morphometry across scanners, protocols, motion and segmenters |
| Question | How reproducible are segmentation pipelines across scanners and sites? | How large is each source of error, and do the parts add up on a held-out dataset? |
| Status | Published: [PMLR 315:4240-4271](https://proceedings.mlr.press/v315/kondrateva26a.html) | Draft, submission to MIDL 2027 (Clinical Translation & Validation track); RQ1 to RQ4 are exploratory, the held-out RQ5 test has been run |
| Source | [`midl2026/`](midl2026/README.md) | [`midl2027/midl27.tex`](midl2027/midl27.tex) |
| Code | [kondratevakate/brain-mri-segmentation](https://github.com/kondratevakate/brain-mri-segmentation) | [`analysis/`](analysis/) in this repository |

**Keywords:** brain MRI, morphometry, segmentation, reproducibility, test-retest, traveling subjects, multi-site, scanner effect, harmonization, head motion, FreeSurfer, FastSurfer, SynthSeg, hippocampus volume, error budget, minimal detectable change.

## Repository map

| Path | What it holds |
|---|---|
| [`midl2027/`](midl2027/) | MIDL 2027 paper: `midl27.tex`, `extension.bib`, figures as numbered in v0.15 (Figure 1 `fig1_budget.png` error budget, Figure 2 `fig_segmentations.png` segmentations on six scanners, Figure 3 `fig_mrart_skull.png` motion against the skull measure, Figure 4 `fig2_segmenters.png` scan vs segmenter, Figure 5 `fig3_correlation.png` error correlation and prediction; appendix "Additional figures": Figure 6 `fig_budget_3d.png` 3D render, Figure 7 `fig_onharmony_contrast.png` ON-Harmony contrast) |
| [`analysis/`](analysis/) | Scripts behind the MIDL 2027 numbers and figures; groups below |
| [`tests/`](tests/) | Tests of the analysis code on synthetic data, plus a check that no personal paths are committed |
| [`docs/PREREGISTRATION_extension.md`](docs/PREREGISTRATION_extension.md) | Research questions RQ1 to RQ5, measures and decision rules of the MIDL 2027 study; frozen versions are git tags (`prereg-v0.14`) |
| [`midl2026/`](midl2026/README.md) | MIDL 2026 paper, camera-ready package, template variants and notes; see its README |
| `midl.cls`, `orcid.png` | MIDL LaTeX class, used by both papers |
| [`FUTURE_WORK.md`](FUTURE_WORK.md) | Ideas written after the MIDL 2026 acceptance |
| [`AGENTS.md`](AGENTS.md) | Short guide for coding agents: where to look, rules, how to build and test |

### Analysis scripts by topic

Every script starts with a one-line docstring that says what it computes; `grep -h -m1 '^"""' analysis/*.py` lists them.

| Topic | Scripts |
|---|---|
| Error budget figures and tables (RQ1 to RQ3) | `budget_sources_v2.py` (per-source SDs used in Figure 1), `budget_main_figure_v2.py`, `budget_bootstrap_ci*.py`, `budget_worst_scanner.py`, `budget_region_sd.py`, `budget_brain_panel.py` |
| Which errors move together (Figure 5) | `budget_fig3_v2.py`, `budget_fig3_correlation.py`, `budget_fig3_segmenter_split.py`, `budget_covariance.py`, `budget_followups.py` |
| Scan or segmenter (RQ4, Figure 4) | `fig2_decomposition_v3.py`, `fig2_segmenters_v2.py`, `fig2_segmenters_extract_v2.py`, `segextra/` (extra segmenters), `tta_*.py` (test-time augmentation), `fastsurfer_floor_simon.py` (rotation floor) |
| Head motion (RQ3, MR-ART; Figure 3) | `mrart_bone_summary.py` (Figure 3), `mrart_motion_volumes.py`, `mrart_qc_sheet.py`, `ds004332_motion/` |
| Skull measure, a head-size reference that should not change | `simon_bone_*.py`, `onharmony_bone_*.py`, `mrart_bone_*.py`, `bone_*.py`, `skull_reg_methods_qc.py`, `simon_skull_fit_qc.py`, `pseudoct_simon.py`, `skull_check_srpbs_m4raw.py` (SRPBS and M4Raw runs; their Figure 1 cells are computed in `budget_sources_v2.py` since v0.15); notes in [`analysis/README.md`](analysis/README.md) |
| Image contrast against volume | `simon_contrast_offset.py`, `contrast_offset_multi.py`, `onharmony_clip0/` |
| Simulation and averaging pilots | `perturb_pilot*.py`, `pilot_*.py`, `m4raw_*.py` |
| Clinical precision and negative controls | `precision_two_questions.py`, `precision_checks_now.py`, `placebo_exposures.py` |
| 3D render (Figure 6, appendix) | `extension_render_budget3d_v7.py` (current), `extension_render_figures.py` |
| Held-out test (RQ5, Traveling Human Phantom) | `thp_rq5/`. Run once: predicted hippocampal spread 3.23%, observed 1.89% (95% interval 1.05 to 2.34), so the budget over-predicted the hippocampus, while for the cortex and white matter the prediction lay inside the observed interval (read per structure); a rerun of the primary fit from the saved inputs reproduced these numbers exactly. Rule in the preregistration |

Older versions of a script (`_v5`, `_v6`, `budget_main_figure.py`) are kept so that earlier figures can be reproduced.

## Data

No imaging data is included, and this repository grants no rights to third-party data. Get each dataset from its provider and follow its terms. Scripts take data locations as required arguments.

| Dataset | Used for | Access |
|---|---|---|
| ON-Harmony | repeats and scanner change (RQ1, RQ2) | OpenNeuro, CC0 |
| SIMON | one person on many scanners over 17 years (RQ2, RQ4) | International Neuroimaging Data-Sharing Initiative, CC BY-SA 4.0 |
| SRPBS traveling subjects | site change (RQ2) | Agreement with the provider (ATR); no redistribution |
| MR-ART (`ds004173`) | head motion (RQ3) | OpenNeuro, CC0 |
| MyConnectome | repeats over months on one scanner (RQ1) | OpenNeuro, CC0 |
| Maclaren test-retest | repeats on one GE MR750, 3 people x 40 scans (RQ1); FastSurfer 2.5.3, in Figure 1 and Table 2 since v0.14 | OpenNeuro, CC0 |
| M4Raw | repeats at low field with thick slices (RQ1), averaging pilot | Zenodo, CC BY 4.0 |
| Traveling Human Phantom | held-out test (RQ5), used once | OpenNeuro, CC0 |
| ADNI | planned 1.5 T against 3 T; no results yet | ADNI Data Use Agreement; no redistribution |

## Build and test

Tests (Python 3.11 with numpy, scipy, pandas, matplotlib, nibabel, SimpleITK, pytest):

```
python -m pytest -q tests
```

MIDL 2027 paper, from the repository root (on Overleaf the main document is `midl2027/midl27.tex`):

```
latexmk -pdf midl2027/midl27.tex
```

MIDL 2026 paper: see [`midl2026/README.md`](midl2026/README.md).

## Cite

For the published MIDL 2026 paper, use the BibTeX in [`midl2026/README.md`](midl2026/README.md) or GitHub's "Cite this repository" button, which reads [`CITATION.cff`](CITATION.cff).

## License

The LaTeX template material (`midl.cls`, template variants) is subject to the [LaTeX Project Public License](https://www.latex-project.org/lppl/lppl-1-3c/). The published MIDL 2026 paper is CC BY 4.0.
