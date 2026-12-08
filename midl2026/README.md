# MIDL 2026: Benchmarking the Reproducibility of Brain Tissue Segmentation Across MRI Scanners

Ekaterina Kondrateva, Abdalla Z Mohamed, Sandzhi Barg, Florian Kofler. *Proceedings of The 9th International Conference on Medical Imaging with Deep Learning*, PMLR 315:4240-4271, 2026.

- Paper page: https://proceedings.mlr.press/v315/kondrateva26a.html
- PDF: https://raw.githubusercontent.com/mlresearch/v315/main/assets/kondrateva26a/kondrateva26a.pdf
- Code: https://github.com/kondratevakate/brain-mri-segmentation
- Camera-ready source, exactly as submitted: git tag [`midl2026-camera-ready`](https://github.com/kondratevakate/brain-mri-segmentation-midl/tree/midl2026-camera-ready) (files were at the repository root then)

The paper compares FastSurfer and SynthSeg inside FreeSurfer on a 17-year single-subject cohort (SIMON) and a nine-site traveling-subject cohort (SRPBS), with Dice, surface Dice, the 95th percentile Hausdorff distance and volume error.

## What is in this folder

| Path | What it holds |
|---|---|
| `camera_ready_fullpaper/` | Self-contained camera-ready package: `midl26_18.tex`, `midl26_18.bib`, `images/`, `midl.cls`, the submitted source zip and OpenReview metadata |
| `midl26_18.tex`, `midl26_18.bib` | The same paper source as in `camera_ready_fullpaper/` |
| `images/` | Figures of the paper plus earlier drafts that the final paper does not use |
| `midl-fullpaper.tex`, `midl-shortpaper.tex`, `midl-samplebibliography.bib`, `hacks/`, `Makefile` | MIDL LaTeX template and early manuscript variants |
| `NEXT_STEPS.md` | Notes written after the acceptance |

## Build

The camera-ready package builds on its own (32 pages):

```
cd midl2026/camera_ready_fullpaper
latexmk -pdf midl26_18.tex
```

## BibTeX

From the PMLR paper page:

```bibtex
@InProceedings{pmlr-v315-kondrateva26a,
  title     = {Benchmarking the Reproducibility of Brain Tissue Segmentation Across MRI Scanners},
  author    = {Kondrateva, Ekaterina and Mohamed, Abdalla Z and Barg, Sandzhi and Kofler, Florian},
  booktitle = {Proceedings of The 9th International Conference on Medical Imaging with Deep Learning},
  pages     = {4240--4271},
  year      = {2026},
  editor    = {Huo, Yuankai and Gao, Mingchen and Kuo, Chang-Fu and Jin, Yueming and Deng, Ruining},
  volume    = {315},
  series    = {Proceedings of Machine Learning Research},
  month     = {08--10 Jul},
  publisher = {PMLR},
  pdf       = {https://raw.githubusercontent.com/mlresearch/v315/main/assets/kondrateva26a/kondrateva26a.pdf},
  url       = {https://proceedings.mlr.press/v315/kondrateva26a.html}
}
```

The paper is published under CC BY 4.0.
