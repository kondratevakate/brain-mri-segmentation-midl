<!-- Public copy of the working preregistration (DRAFT, not frozen). Relative paths such as acq_factors_v1/ refer to
the project's data folder, which is not in this repository; no participant data or IDs are included here. -->

# Preregistration: error budget of automated volumes for deep brain structures

Status: **DRAFT v0.3, 2026-12-11. Not approved.** Nothing in section 8 runs before the PI's written approval. v0.1 and v0.2 are kept unchanged in the project's data folder.

**Changed since v0.2:** SIMON native voxel sizes now read from the raw BIDS headers for all 196 keys
(`acq_factors_v1/simon_geometry_v1.tsv`, script `simon_geometry.py`): 186 at 1.0 mm iso, the rest 0.6-0.94 mm; section 2
voxel-size row adds SIMON; T3 gains an acquired anchor (SIMON ses-032 Skyra and ses-033 Prisma each hold a 0.83 mm and
a 1.0 mm iso MPRAGE in the same session, same TR 2.3 s, TI 0.9 s, coil Head_32, read from sidecars). Section 3 target-precision rows filled from tool-verified sources (9 rows; Fjell2009
marked for verbatim re-check) and a proposed rule for the per-structure target. T7 included whole (a + mirror test
b) (PI decision). Contrast-sensitivity term added as T4c (PI decision).

Exploratory line on the unified numeric dataset, separate from the MIDL 2027 paper: no paper numbers change from here;
such changes go through the paper's own revision process.

**Changed since v0.1:** the main question is now the error budget per deep structure (PI decision 2026-12-11); H1-H12 become parts of the budget; new terms T1b (sub-voxel shift),
T3 (resolution) and T7 (left-right symmetry, proposed after the PI's question on 2026-12-11) need a smoke run and QC
first; acquisition factors are restricted to those that vary within subject (section 2); correction: SIMON has 22
scans at 1.5 T (20 with FastSurfer), not "2 sessions"; the full-run manifest is `image_features_full_v2_inputs`;
H8 sources verified.

## 0. What was seen before this document (disclosure, checked against the files on disk)

This preregistration is **not blind**. Seen before writing it:
1. **Analyses A and B** (commit 66f2949, `analysis_v1/REPORT.md` sections 2-3), run from the superseded
   `analysis_v1/ANALYSIS_PLAN.md` before any preregistration (an instruction to start with the preregistration was misread as
   "freeze early"): scanner SD 1.7-4.9 % vs repeat SD 0.5-2.6 % (ON-Harmony, SRPBS); ON-Harmony scanner SD driven by
   the GE MR750 (-7.5 % hippocampus); SIMON tool SD 3-33 %, tool x session interaction 1.4-3 %.
2. **The MIDL paper's own results** on the same datasets.
3. **MRIQC cross-check** on 37 MR-ART scans (`image_features_mrart_mriqc_v1/compare`).
4. **Smoke set** of the v2 features: 69 non-SRPBS scans (`image_features_smoke_v2`, 69/69 computed, 0 errors) and its
   review (`image_features_smoke_v2/review`: 280 numeric features, 220 with coverage > 0.8, 32 redundancy clusters,
   within-subject rho of every feature with the MR-ART radiologist score on the 37 MR-ART smoke scans; numbers in
   FEATURE_CATALOG.md section 4). QC sheets viewed by eye for 24 scans.
5. **Literature additions** on 2 scans (`lit_additions_test_v1`) and unringing on 5 scans (float32 vs float64 check).
6. **Acquisition factor table** (`acq_factors_v1/within_subject_factor_table.txt`) and **SIMON native geometry**
   (`acq_factors_v1/simon_geometry_v1.tsv`): metadata only, no volumes.
7. **Literature on volume-change interpretation** (verified by tool, 2026-12-11): Alves2023 (anti-amyloid antibodies:
   accelerated ventricular enlargement correlated with ARIA), Belder2024, Narayanan2020 (physiological vs technical vs
   neurodegenerative share of whole-brain change), Clarkson2009 (registration as good as phantom for scaling).
Consequences: hypotheses restating a seen pattern are labelled **(seen)** and tested only on data not used to see
them, or reported as in-sample replication with that caveat. Every test is repeated without the 69 smoke scans (S0).

## 1. Question, outcome, units

**Main question.** For each deep structure (thalamus, caudate, putamen, pallidum, hippocampus, amygdala), how large is
each source of volume error, in % volume, relative to the repeat-scan SD, and which source dominates? The answer maps
to a direction: super-resolution or acquisition resolution (T1, T3), new models (T2), acquisition and QC (T5),
distortion and scaling correction (T6), protocol and contrast harmonisation or contrast-robust models (T4).
Secondary structures: cortex, white matter, lateral ventricles (as in v0.1).

- Volume on log scale; effects in % = 100 x difference of natural-log volumes.
- Within-subject discrepancy d(scan, structure) = 100 x (log V_scan - leave-one-out median log V of the same subject's
  other scans, same segmenter, same value definition).
- Primary segmenter FastSurfer 2.5.3 `label_voxel_count`; other tools in T2 only.
- Exclusions (minimal, fixed): `flag_zero_core_structure`, `flag_not_volumetric_t1`, `flag_segmentation_failure`,
  augmented copies (only `none`, or `r0` where a tool has only r0), subjects with < 2 eligible scans. ds004332 strong
  motion stays in, sensitivity S1 without it.
- SRPBS: aggregates only, no image features, IDs never printed. M4Raw: SynthSeg only, excluded from feature analyses.
- Features: only **keep** rows of FEATURE_CATALOG.md; robust z (median/MAD) in the pooled set.

## 2. Data: which factors can be separated (measured from sidecars and headers)

Within-subject variation in the full-run manifest (cells: distinct values | subjects with >= 2 scans where the factor
varies | subject x model cells where it varies). SIMON counts from the volume table (196 scans, 1 subject).

| factor | where it varies within subject | separable from scanner model? |
|---|---|---|
| field strength | SIMON only (1.5 T: 22 scans on 4 models; 3 T: 89 scans on 12 models; 85 unknown) | no: model nested in field; field estimated across models within one person, model as random effect, weak |
| vendor, model | ON-Harmony (20 subjects, 3 vendors, 6 models), THP (5 subjects, 2 vendors), SIMON, MyConnectome (1 subject) | they are the factor |
| physical unit (same model) | ON-Harmony (30 subject x model cells), SIMON (up to 5 units per model) | **yes**: unit-to-unit spread within model |
| software version | ON-Harmony (9 versions), SIMON (up to 7 per model) | ON-Harmony no (0 cells); SIMON partly, confounded with calendar time |
| sequence family, TR/TE | ON-Harmony (10 subject x model cells), MyConnectome | **partly** (ON-Harmony has two T1 protocols on some scanners) |
| TI, flip, bandwidth | ON-Harmony, SIMON, MyConnectome | no in ON-Harmony (0 cells); SIMON partly |
| voxel size | THP (4 subject x model cells), MyConnectome, SIMON (same-session 0.83 vs 1.0 mm pairs on Skyra and Prisma; ses-030 0.6 vs 1.0 mm on Ingenia CX but TR differs) | **partly** (THP; SIMON 2 clean pairs, 1 subject) |
| 2D vs 3D | MyConnectome only (the 2D scan is excluded) | no |
| head-coil name / channels | MyConnectome, SIMON; ON-Harmony coverage 36-45 % | no |
| PE direction, acceleration, partial Fourier | THP (PE), MyConnectome, SIMON | weak |
| distortion correction (ND vs DIS) | SIMON, MyConnectome (1 subject each); MR-ART 2 values, not within subject | no |
| prescan normalise (NORM) | **ds004332: 3 subjects on the same scanner** | **yes** (clean on/off contrast, small n) |
| scanner age (intro_year) | follows model | no |
| gradient system | not in any sidecar | not estimable |

Rule: a factor enters a confirmatory estimate only where the table says "yes" or "partly" with >= 3 cells; all other
acquisition factors are reported descriptively as confounded.

## 3. Reference scale

- **Repeat SD** per structure: robust residual SD of d over same-session repeats (blocks per dataset: ON-Harmony
  subject x site x model, 25 cells of 2-7 scans; THP subject x site x model, 13 cells of 2-5; Maclaren subject,
  3 x 40; SIMON same-day subject x site x model). MR-ART and ds004332 are not used for repeat SD (one scan per
  condition / motion design).
- A term is **relevant** if its SD exceeds 0.5 x repeat SD of that structure; **dominant** if its 95 % CI lies above
  every other term's CI. Minimal detectable change for one scan pair: 2.77 x repeat SD (reported).
- **Target precision ("what we want to see", PI, 2026-12-11):** per structure, the change a
  longitudinal or trial use needs to detect, taken only from tool-verified sources; the report names the budget term
  that blocks reaching it. Rows below verified 2026-12-11 from PubMed abstracts unless marked; signs as
  the source reports them. Status tags: **abstract** = number read in the PubMed abstract; **full text** = read in PMC
  full text; **summary, re-check** = taken from a fetched summary of the PMC tables, must be re-read verbatim before
  freeze.

  | structure | quantity | value | population | source | status |
  |---|---|---|---|---|---|
  | hippocampus | atrophy %/yr | AD 4.66 (CI 3.92-5.40), controls 1.41 (0.52-2.30) | meta-analysis, 595 AD, 212 controls | Barnes2009 Neurobiol Aging 10.1016/j.neurobiolaging.2008.01.010 | abstract |
  | hippocampus | atrophy %/yr over 9 methods; n/arm | AD -1.5 to -7.0, controls -0.4 to -1.4; 12-mo trial, 25 % effect, 80 % power: 158-190/arm | MIRIAD 46 AD, 23 controls | Cash2015 NeuroImage 10.1016/j.neuroimage.2015.07.087 | abstract |
  | hippocampus, amygdala, thalamus, putamen, pallidum, caudate | 1-yr change % | healthy -0.84, -0.81, -0.69, -0.43, -0.40, -0.24 (n.s.); AD -3.75, -3.79, -1.51, -1.45, -0.90, -1.49 | ADNI 1.5 T FreeSurfer, 142 healthy, 122 AD | Fjell2009 J Neurosci 10.1523/JNEUROSCI.3252-09.2009 | summary, re-check |
  | thalamus | atrophy %/yr; n/arm | MS -0.71 (CI -0.77 to -0.64), controls -0.28; 80-100/arm for 24 mo | 520 MS, 81 controls | Azevedo2018 Ann Neurol 10.1002/ana.25150 | abstract |
  | caudate | excess atrophy %/yr over controls | preHD +1.37, early HD +2.86 (2.34-3.39) | TRACK-HD 12 mo, 116 preHD, 114 HD, 115 controls | Tabrizi2011 Lancet Neurol 10.1016/S1474-4422(10)70276-3 | abstract |
  | striatum, pallidum | atrophy %/yr | 1.8 to 4.01 (far to near onset) | PREDICT-HD, 211 prodromal, 60 controls | Aylward2011 JNNP 10.1136/jnnp.2010.208264 | full text |
  | whole brain, ventricles (framing) | n/arm, 20 % slowing | 6-mo trial: ventricular BSI 165 vs brain BSI 410 (90 % power); 228 vs 387 with 5 serial scans | 38-46 AD | Schott2005 Neurology 10.1212/01.wnl.0000167542.89697.0f; Schott2006 J Neurol 10.1007/s00415-006-0173-4 | abstract |
  | caudate ... thalamus | repeat-scan CV | 1.6 (caudate) to 6.1 (thalamus) | 3 subjects x 40 scans, FreeSurfer 5.1 | Maclaren2014 Sci Data 10.1038/sdata.2014.37 | abstract (same data as our Maclaren block) |
  | pooled deep structures | between-session variability | < 4.3 % older, < 2.3 % younger | FreeSurfer, n = 15 + 10 | Jovicich2009 NeuroImage 10.1016/j.neuroimage.2009.02.010 | abstract |

  Not available from verified sources: disease vs matched-control %/yr for amygdala and pallidum other than Fjell2009;
  TRACK-HD putamen %/yr (not in abstracts, full text not in PMC); per-structure test-retest from Jovicich2013.
  Proposed derived target (proposal, needs the PI's decision; computed at report time, not now): per structure, target = half the disease-minus-control
  annual difference (e.g. a 50 % slowing in a 12-month trial); the blocking term is the largest budget term whose SD
  exceeds target / 2.77.

## 4. Budget terms (estimation; each with a 95 % cluster-bootstrap CI over subjects)

**T1 Discretisation floor.**
- T1a analytic (no new compute): for a structure with surface area A (from its label mesh) and voxel edge h, assuming
  independent partial-volume errors over boundary voxels, SD_V approx h^2 x sqrt(A / 12) (our derivation from a uniform
  occupancy error per boundary voxel; an approximation, to be checked against T1b). Reported per structure at 0.8,
  1.0, 1.2 mm.
- T1b sub-voxel shift (new experiment, smoke first): each image shifted by 0.25 and 0.5 voxel along each axis and one
  random 3D shift, by a Fourier phase ramp (no interpolation blur; a linear-interpolation shift is run once as the
  rival "blur, not grid" check), then re-segmented with FastSurfer. Term = SD of d across shifts. The image content is
  identical by construction, so this is a known-truth anchor for the floor. (H6 sits here: repeat |d| grows with
  ambig x pvf.)

**T2 Model limit.** SD across segmenters on the same scan (SIMON, up to 11 tools; ON-Harmony RQ4 reruns once imported),
minus T1b in quadrature. (H1, seen in SIMON -> confirmatory on ON-Harmony.)

**T3 Resolution (new experiment, smoke first).** Degradation ladder from the best to the worst extreme of the data
(from scan_features_table_v3: smallest voxels THP 0.22 mm3 and MyConnectome 0.34 mm3; ds004332 0.79;
ON-Harmony/MR-ART 1.0; Maclaren 1.33; M4Raw 0.3 T, 0.94 x 0.94 x 6 mm = 5.27 mm3). The highest-resolution THP and
MyConnectome scans (and ds004332 ~0.9 mm) are reduced to 1.0, 1.2 and 1.5 mm isotropic and to an M4Raw-like
0.94 x 0.94 x 6 mm rung by k-space truncation with a Hann taper, then re-segmented, so the extremes bracket the budget.
M4Raw itself has no within-subject partner at another field and enters only as the low-field end, descriptively. Term = slope of d per mm and |d| at
each level against the native-resolution segmentation. Acquired anchor (rival "synthetic reduction is not real
acquisition"): in SIMON ses-032 and ses-033 the 0.83 mm scan reduced to 1.0 mm is compared with the 1.0 mm scan acquired
in the same session; reported descriptively (2 pairs, 1 subject). Limit: says nothing below 0.8 mm; whether super-resolution helps
is read from the slope, not measured (Ratcliffe2025 found SynthSR did not remove through-plane partial-volume effects;
to be read in full before any claim).

**T4 Scanner, field, contrast.** Within subject: vendor/model SD (ON-Harmony, THP, SIMON), unit-within-model SD
(ON-Harmony, SIMON), field (SIMON, nested), sequence family (ON-Harmony cells). H3: contrast features (gwc_boundary,
lc_<s>, bcnr_<s>) reduce the scanner SD by >= 0.5 x repeat SD; two-sided for deep structures (no verified source gives a
direction). H7 (seen): MR750 hippocampus offset explained by image features, in-sample replication only.
- **T4c Contrast sensitivity (PI decision 2026-12-11).** Per structure, the volume
  shift per 1 % change in grey/white contrast: within-subject slope of d on 100 x (log gwc_boundary - subject median
  log gwc_boundary), mixed model with a random slope per dataset, 95 % cluster-bootstrap CI over subjects; two-sided
  (no verified source gives a direction). Reported as % volume per % contrast and as the volume shift implied by the
  within-subject contrast range seen in each dataset. Rationale (hypothesis, not a claim): if an intervention or disease
  changes tissue contrast, the segmenter turns it into an apparent volume change; this links the budget to the
  "volume paradox" reading of anti-amyloid trials (Alves2023 doi:10.1212/WNL.0000000000207156, Belder2024
  doi:10.1016/S1474-4422(24)00335-1; both verified 2026-12-11 ). Rival: contrast co-varies with scanner,
  so T4c is estimated with model as a fixed effect and also within subject x model cells (ON-Harmony repeats).

**T5 Image quality.** MR-ART motion conditions and the quality features. H4: background/ghost features beat the
radiologist score for d (deep structures, cortex); direction: more artefact -> lower GM volume (Reuter2015: motion
lowers GM volume; the abstract does not state hippocampus). Confirmatory on the ~399 MR-ART scans outside the smoke set.

**T6 Geometry.** H5: skull_cap_scale_volume_pct predicts d with slope 1 (CI must include 1 and exclude 0). Distortion
correction (H9, ND vs DIS) only descriptive (not separable, section 2). Prescan normalise: ds004332 on/off, 3 subjects,
descriptive with CI.

**T7 Left-right symmetry (PI decision 2026-12-11: both part a and the mirror test b).** Part b still needs its smoke run and QC by eye before the
full run.
Per-hemisphere volumes exist in `table_v2/unified_volumes_long.parquet` (Left-/Right- structures); the scan table has
only asym_<s>. True asymmetry is fixed within a subject, so its variance across repeats, scanners and segmenters is
error. L and R come from the same image, scanner and moment.
(a) Common-mode vs differential split, no new compute: repeat SD of (L + R)/2 vs of the asymmetry index
(L - R)/mean; scanner scaling, global contrast and field act on both sides and cancel in L - R; lateralised errors
(receive-coil profile, head off isocentre in gradient non-linearity, PE-direction distortion) do not. Test: does the
asymmetry index vary with scanner within subject more than with repeats? (b) Mirror test (new experiment, smoke first):
flip the image left-right, re-segment; the label "Left" in the flipped image covers the tissue of "Right" in the
original, so their difference is the segmenter's laterality bias with known truth.

**Predictor of poor deep-structure segmentation.** Per scan, |d| (repeat inconsistency) and, in SIMON, segmenter
disagreement, regressed on kept features (boundary CNR, sharpness, noise, artefact) with leave-subject-out CV (ridge and
random forest; R^2 with bootstrap CI). The proxy labels are not independent of true change, so the predictor is checked
against the known-truth anchors: T1b shift SD, T7b mirror bias, and (if the PI agrees to fetch it) a synthetic phantom
with known labels (BrainWeb, Collins1998). Registry phantoms (phantom-of-bern-ds004560, nist-mds2-2357-t1-phantom) are
candidates for T1 and T6 only; their contents are not yet checked.

## 5. Secondary hypotheses (BH q 0.05 within family)

H2 head size modulates FastSurfer vs SynthSeg (two-sided). H8 time of day -> ventricles (+) and tissue (-)
(Nakamura2015: time-of-day fluctuation of brain parenchymal fraction; Kim2024: diurnal variation in 1,003 older adults;
dehydration effects Nakamura2014). H10 coil channels and noise_wm_over_air -> |d| (descriptive where confounded).
H11 defacing index -> d of amygdala and hippocampus. H12 full catalog screen, every kept feature x 9 structures,
exploratory label regardless of q.

## 6. Models

- Within-subject additive least squares with dataset fixed effects; cluster bootstrap over subjects (2,000); factor SDs
  with sum-to-zero effects, corrected for estimation noise (as `analysis_ab.py`). Budget terms combined in quadrature
  only where the design makes them independent; otherwise reported side by side, not summed.
- Sensitivity M1: crossed REML mixed model for T2/T4, reported only if its placebo component < 0.25 of the real one.

## 7. Multiplicity, placebo controls, rival explanations

- Primary family: the dominance claims for the 6 deep structures (Holm, alpha 0.05) and H1, H3, H4, H5 on deep
  structures (Holm). H7 is in-sample (seen).
- Placebo: (P1) feature permuted within subject, 1,000x; (P2) scanner labels permuted within subject; (P3) pure-noise
  and file-name-hash features must come out null; (P4) negative-control outcomes (defacing -> thalamus; time of day ->
  pallidum); (P5, T7) L/R labels swapped at random per scan must give zero laterality bias.
- Rival explanations for every positive result, cheapest first: (1) **our pipeline is wrong** (feature bug, labels
  resampled wrongly, keys misjoined; check extreme cases by eye and one scan by hand); (2) the feature measures the file
  (mgz vs NIfTI, rescaling, zero-filled air, defacing); (3) confounding by design (section 2); (4) coupling by
  construction (segmentation-derived features use the subject's median scan); (5) segmentation failures dominate (S1);
  (6) small numbers (n per cell reported; no test with < 3 levels); (7) for T1b/T3: the shift or downsampling operator
  itself, not the grid or resolution, causes the change (rival operator run once).
- Before any claim: plot it, open the extreme cases, run the placebo, label it measured or hypothesis.

## 8. Execution order and gates

1. Literature-only smoke run on the 69 smoke scans (3 idle processes, after the SRPBS SynthSeg load ends), catalog
   rebuilt with `--extra`; n4_log_bias_range vs MRIQC inu_range on MR-ART.
2. Fill SIMON voxel sizes from the image headers (voxel_vol_mm3 is empty for all 196 SIMON scans; needed for T1a, T3).
   Smoke for the new experiments T1b, T3, T7b on 6 evenly spaced non-SRPBS scans with QC sheets (shifted and reduced
   images, labels drawn); timing measured on 1 scan first. the PI's verdict on the sheets.
3. **the PI's OK on this document (typed in the explore chat).** Freeze: commit hash written here.
4. Full feature run v2 on `image_features_full_v2_inputs/manifest.tsv` (1,040 scans, idle priority, no GCP without
   the PI's approval), QC sheets of evenly spaced scans to the PI; T1b/T3/T7b on their fixed subsets.
5. Import ON-Harmony RQ4 reruns (T2/H1); budget estimates, H-tests, predictor.
6. `REPORT.md` and a Russian summary.

## 9. Deviations

Logged here with date and reason before the affected result is looked at.
