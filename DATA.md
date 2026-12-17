# Data

No research data is stored in this repository. Data lives under `C:\Projects\data` (synced between the owner's two laptops)
and, for some datasets, in a cold cloud bucket or on a backup drive. The full map of where each dataset lives and
which repos read it is `C:\Projects\data\_registry\WHERE.md` (regenerate with
`python -I C:\Projects\data\_registry\tools\where.py`); the source of truth is the registry
`C:\Projects\data\_registry\datasets.json`. Rules for using data: `C:\Projects\data\AGENTS.md`.

## What this code mentions (code grep, 2026-12-17)

A mention is not proof of use; edit this list by hand when you know better.

| dataset or folder | kind | GB | tiers | flags |
|---|---|---:|---|---|
| brain-mri-segmentation-midl | project-output | 35.55 | laptop | only-copy |
| mri-face-avatar-benchmark | project-output | 2.40 | laptop | only-copy |
| m4raw | registered | 5.96 | laptop + backup drive + upstream |  |
| mr-art-ds004173 | registered | 15.53 | laptop + upstream |  |
| simon | registered | 11.35 | laptop + gcs | path-missing DUA |

Tiers: laptop = `C:\Projects\data`; gcs = cloud bucket; backup drive = verified copy on an external drive;
upstream = re-downloadable from the source. Flags: only-copy = laptop is the only copy; DUA = credentialed or
restricted data (do not copy outside the owner's machines without the owner's OK).
