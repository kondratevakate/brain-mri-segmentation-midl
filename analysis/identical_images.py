"""One rule for identical images stored under several names (used by Table 2, Fig 3 and C8).

SRPBS ships the same image under more than one name: the ATT cycles repeat the ATV image of a person
(byte-identical, md5 checked 2026-12-07), and two people share one image at two sites (registry note
2026-12-03). A scan is identified by all its measured values (contrast measures and volumes, rounded).

- An image that appears under two or more people cannot be assigned to one person: every copy is removed.
- An image repeated inside one person is kept once (the first row in the table's order).

The rule needs no site list, so it also holds for tables that were not pre-cleaned by hand.
Columns and rounding are explicit arguments; the constants below are the values the paper uses and every
caller passes them on purpose.
"""
from __future__ import annotations

import pandas as pd

CONTRAST_COLUMNS = ["gm_wm", "hip_wm", "cnr", "csf_wm", "hip_wm_local", "shading"]
VOLUME_COLUMNS = ["hippocampus_ml", "amygdala_ml", "thalamus_ml", "cortex_ml", "white_matter_ml",
                  "lateral_ventricles_ml"]
IDENTITY_COLUMNS = CONTRAST_COLUMNS + VOLUME_COLUMNS
IDENTITY_DECIMALS = 5
SRPBS_SCANS_AFTER_RULE = 95  # 143 rows - 4 shared between two people - 44 repeated copies (2026-12-09)


def image_signature(s: pd.DataFrame, columns: list[str], decimals: int) -> pd.Series:
    missing = [c for c in columns if c not in s.columns]
    if missing:
        raise ValueError(f"identity columns missing: {missing}")
    if s[columns].isna().any().any():
        raise ValueError("identity columns contain missing values; a scan cannot be identified")
    return s[columns].round(decimals).astype(str).agg("|".join, axis=1)


def drop_identical_images(s: pd.DataFrame, columns: list[str], decimals: int) -> tuple[pd.DataFrame, dict]:
    """Return (kept rows with a fresh index, counts {'shared_between_people', 'repeated_copies', 'kept'})."""
    sig = image_signature(s, columns, decimals)
    shared = s["person"].groupby(sig).transform("nunique") > 1
    s, sig = s[~shared], sig[~shared]
    dup = sig.duplicated()
    kept = s[~dup].reset_index(drop=True)
    return kept, {"shared_between_people": int(shared.sum()), "repeated_copies": int(dup.sum()),
                  "kept": len(kept)}


def check_one_person_per_image(s: pd.DataFrame, columns: list[str], decimals: int) -> None:
    """Raise if any image appears twice (under one or two people)."""
    sig = image_signature(s, columns, decimals)
    if sig.duplicated().any():
        raise ValueError(f"{int(sig.duplicated().sum())} rows repeat an image already in the table")
