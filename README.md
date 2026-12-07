# Benchmarking Brain Tissue Segmentation Across MRI Scanners

How much can an MRI-derived anatomical measurement change when the scanner or the segmentation pipeline changes, even if the person being scanned stays the same?

This repository contains the manuscript source and figures for a brain MRI reproducibility study. It is the entry point for understanding the benchmark; the analysis code is in the [companion repository](https://github.com/kondratevakate/brain-mri-segmentation).

- [Manuscript source](midl-fullpaper.tex): study design, comparison across scanners and pipelines, and interpretation of measurement variability.
- [Example figure](images/srpbs_sub-01_pipelines_hippo_amyg.png): hippocampus and amygdala measurements for one SRPBS participant across scanners and segmentation pipelines. This is an illustrative case, not a population estimate.
- [Related public PhD dissertation](https://cris.maastrichtuniversity.nl/en/publications/towards-robust-3d-deep-networks-for-brain-mri-analysis/): broader context on robustness in brain MRI analysis.

![Hippocampus and amygdala measurements across scanners and pipelines for one SRPBS participant](images/srpbs_sub-01_pipelines_hippo_amyg.png)

The benchmark is for research. Consult the companion repository and dataset providers for access requirements; this repository does not grant rights to third-party data.

## LaTeX template and build notes

LaTeX template for the [MIDL Conference](http://midl.io), using the JMLR / PMLR style.

### Usage

See the [JMLR template documentation](http://mirrors.ctan.org/macros/latex/contrib/jmlr/jmlr.pdf).

- `midl-fullpaper.tex` is intended for full paper submissions.
- `midl-shortpaper.tex` is intended for short paper submissions.

### Template license

The LaTeX template material is subject to the [LaTeX Project Public License](http://www.ctan.org/license/lppl1.3).

### Related software

- https://ctan.org/tex-archive/macros/latex/contrib/jmlr
- http://www.dickimaw-books.com/software/makejmlrbookgui/
