# How much of a brain volume change is the scanner?

Preregistration draft v0.14, 2026-12-07 (v0.2 2026-11-23; v0.3 2026-12-02 adds section 4a; v0.4 adds section 4b, the physics-simulation pilot; v0.5 adds section 4c, negative-control exposures; v0.6 adds three follow-up checks to 4c; v0.7 corrects the reading of the software-version check; v0.8 adds the per-axis skull scale check to 4c; v0.9 adds the image-contrast check to 4c; v0.10, 2026-12-04, adds its replication on SRPBS and MyConnectome; v0.11 replaces the hypothesis list of section 2 with four independent research questions and one closing falsifiable question, reports every question by six structure categories, maps H1 to H8 onto the questions and moves the correction methods to a follow-up paper; v0.12, 2026-12-06, fixes the RQ5 held-out dataset (Traveling Human Phantom) and criterion (95% prediction interval) and adds the leave-one-dataset-out version as a secondary analysis; v0.13, 2026-12-07, freezes for RQ5 which scans enter, the model and the observed and predicted quantities, after reading the sidecars only; v0.14, 2026-12-07, records the author's two decisions on RQ5: the repeat visits at one site count as one site, and the quadrature prediction rule stays). Ekaterina Kondrateva. For feedback; values marked PROPOSED are frozen before any confirmatory run. [CONFIRM] = unverified.

Where: Zenodo (timestamped, DOI, versioned), before the MIDL 2027 submission. Fallback: OSF Registries, "Secondary Data Preregistration" template, if a venue asks for a dedicated registry.

## 1. Background and data already seen

Our MIDL 2026 paper (SIMON, SRPBS; FreeSurfer 8, FastSurfer, SynthSeg) found cross-site volume changes up to 10% in small structures, below 1% within a scanner. Sessions were processed cross-sectionally, FreeSurfer 8 (= SynthSeg inside) served as reference, and variance sources were not separated. This study fixes those three points.

Already seen: SIMON and SRPBS (cross-sectional, MIDL paper); a pilot method floor on one of the author's scans (SynthSeg, +/-3 degree rotation, both copies interpolated): 1.4% median volume difference vs 16.7% across scanners; FreeSurfer 7.4 cross-sectional recons for 2018 and 2022; FastSurfer 2.5.3 seg-only on all 436 MR-ART T1w (2026-11-25) and on 24 of 26 MyConnectome T1w (2026-11-30); the precision checks of section 4a and the physics-simulation pilot of section 4b (5 MR-ART people, 30 M4Raw people); the negative-control exposure run of section 4c (SIMON and MyConnectome scan dates against lunar phase, Kp and time of day) and its three follow-up checks (head position, software version, day state). These are exploratory and are not repeated as confirmatory results.

## 2. Research questions

Four questions are independent: each can be answered without the others. The fifth closes the study and can be confirmed or refuted. The hypothesis list of v0.2 to v0.10 (H1 to H8) is mapped onto them in 2.4; no hypothesis is dropped without a note.

### 2.1 Structure categories

Every question is reported for six categories. Hippocampus stays the primary outcome. Which error source dominates each category is a hypothesis, tested in RQ5.

| Category | Measures | Role |
|---|---|---|
| 1. Global | whole brain, total intracranial volume (TIV) | size reference |
| 2. Cortex | cerebral cortex, 9 cortical ROIs (DKT) | far from the head centre |
| 3. Small deep structures | hippocampus (primary), amygdala, thalamus | clinical targets |
| 4. CSF and ventricles | lateral ventricles, CSF | changes within a day (section 4c) |
| 5. Bone and head | skull cap similarity scale (the registration measure of this project); SAMSEG volumes "Skull", "Soft_Nonbrain_Tissue", "Intra-Cranial" | geometric reference; in RQ2e CT is the reference for bone |
| 6. Vessels, T1w only | (a) vessel label, (b) choroid plexus, (c) white matter hypointensities, reported separately | no angiography data |

SAMSEG is the Sequence Adaptive Multimodal SEGmentation tool of FreeSurfer; its three head volumes above are read from samseg.stats.

Which method gives which vessel measure. Read 2026-12-06 from the stats files of SIMON, the first 4 scans in the archive listing per method (not necessarily the same scans), volumes in mm3:

| Sub-measure | FreeSurfer 7.4 | FastSurfer | SAMSEG | FreeSurfer 8 |
|---|---|---|---|---|
| (a) Vessel, labels 30 and 62, per side | 2.2 to 46.2 | 0.0 | 47 to 78 | 0.0 |
| (b) Choroid plexus, labels 31 and 63, per side | 199 to 925 | 222 to 489 | 578 to 843 | 0.0 |
| (c) White matter hypointensities, label 77 | 813 to 1248 | 902 to 1623 | 1121 to 1409 | 18.5 to 71.4 |

- (a) comes from FreeSurfer 7.4 and SAMSEG only. (b) comes from FreeSurfer 7.4, FastSurfer and SAMSEG. (c) is written by all four, but the FreeSurfer 8 value is an order of magnitude smaller, so it is not compared with the others before the label definitions are read.
- Use of (c) as a marker of small vessel disease is taken from the literature and not yet sourced [CONFIRM].
- Limit, stated in advance and not a finding: volumes of tens of mm3 are expected to be dominated by partial volume. For (a) the study reports whether the label is repeatable at all, before any comparison between scanners.
- Clinical precision targets exist only for the hippocampus (section 4a). Targets for the other categories are not sourced [CONFIRM].

### 2.2 Independent questions

RQ1, repeatability. How much does a volume vary when the acquisition is unchanged (same device, protocol and software) and only time differs: same session, days, months, years?
- Data: SIMON, MyConnectome, Maclaren ds000239 (not downloaded), ON-Harmony repeats within a scanner.
- Reading: within-subject SD and MDC95 per category and time scale. Time of day is a covariate for the ventricles.

RQ2, change of acquisition, one factor at a time.
- 2a, device at the same protocol: ON-Harmony, SRPBS traveling subjects. The Traveling Human Phantom ds000206 is not used here: it is held out for RQ5.
- 2b, protocol on the same device: the ON-Harmony scanner whose T1w uses TI 0.45 s against 0.88 s on the others [CONFIRM from the sidecars]; the SIMON GE pair of section 4a.
- 2c, software version: the SIMON version steps of section 4c, ON-Harmony Philips.
- 2d, field strength, 1.5 T against 3 T: ADNI 1 pairs (not downloaded; local script only, under the data use agreement); the SIMON scans at 1.5 T; the author's 2022 scan.
- 2e, modality: T1w against T2w or FLAIR through a contrast-agnostic segmenter (SynthSeg), and CT against MRI for skull, TIV and possibly ventricles only. The hippocampus is not visible on CT, and a pseudo-CT is not a CT. A paired CT and MRI dataset is not yet chosen or licence-checked.
- Reading: the offset per factor and category, with the RQ1 repeatability as the noise floor.

RQ3, motion. How large is the volume error under head motion, by category?
- Data: MR-ART; ds004332 (not downloaded).
- Reading: error against the still scan by motion level and radiologist score (1 to 3).

RQ4, image or segmenter. Do the offsets of RQ1 to RQ3 agree in direction and size across 10 segmentation methods?
- Data: SIMON outputs of FastSurfer, FreeSurfer 7.4, FreeSurfer 8 and SAMSEG are local (`segprod-simon-v1-20261203`); 6 more methods are not yet run.
- Before any comparison between methods, a definition table per label is written. Reason, measured on 4 SIMON scans per method: label 24 "CSF" is about 800 mm3 in FreeSurfer 7.4 (713 to 920) and FastSurfer (859 to 933), 262 to 291 cm3 in FreeSurfer 8 and 330 to 399 cm3 in SAMSEG. The FreeSurfer 8 aseg.stats command line uses synthseg.tiv.dat. That the larger values include extracerebral CSF is a hypothesis, not checked against the documentation. Choroid plexus and vessel are 0.0 in FreeSurfer 8 on the same scans.
- Reading: an offset that all methods share points to the image; an offset that changes sign or size with the method points to the segmenter.

### 2.3 Closing question

RQ5, does the budget add up? The variance components measured in RQ1 to RQ4 predict the total error of a volume change under a given acquisition change. On a dataset not used to estimate the components, the observed error matches the prediction within a tolerance fixed in advance.
- Prediction (decided 2026-12-07): the components that the acquisition change switches on are added in quadrature to the RQ1 repeatability, per category: predicted total SD = sqrt(sum of the component variances). Sources are assumed independent; an interaction shows up as an observed SD above the interval (criterion below).
- Held-out dataset: Traveling Human Phantom, OpenNeuro ds000206 snapshot 1.0.0. Downloaded 2026-12-06 (T1w only, 67 files: 5 people with 11 to 15 scans each and a ball phantom with 2), not segmented, and it stays untouched until this preregistration is frozen. ON-Harmony is already partly seen and cannot serve.
- Criterion: the components of RQ1 to RQ4, estimated on the other datasets, give a predicted between-site SD of the hippocampal volume difference on this dataset. RQ5 is confirmed if the observed SD falls inside the 95% prediction interval (bootstrap over people) and refuted otherwise. Observed above the interval: the sources interact, or one is missing. Observed below it: the components are overestimated or counted twice. Both outcomes are reported.
- Scope limits, stated in advance: 5 people, 3 T only, two vendors (Siemens TrioTim, Philips Achieva), 8 sites, so this test covers RQ1 and RQ2a only; field strength, modality, motion and the segmenter comparison are not tested by it. With 5 people the interval is wide: a pass is weak evidence, a fail is strong.
- Seen before freezing, 2026-12-07: the T1w sidecars and image hashes of this dataset (65 scans of 5 people, no duplicate images). No segmentation was run and no volume was read.
- Scans that enter: the 53 scans at about 1.1 mm. The 12 scans of the 0.6 mm protocol at one site (4 people) are excluded from the primary test and reported separately as a protocol contrast (RQ2b).
- Model: 100 x ln(volume) ~ person + site + person:site + residual, variance components by REML (`fit_vc` in `analysis/budget_covariance.py`), 95% interval by bootstrap over the 5 people.
- Observed quantity: the within-person SD across sites for one scan per site, sqrt(site + person:site + residual). Predicted quantity: sqrt(device component of RQ2a + repeatability of RQ1), both estimated on the other datasets.
- Limits of this dataset, stated in advance: vendor is nested in site (Philips Achieva at 3 sites, Siemens TrioTim at 5), so site and vendor are not separated. The residual rests mainly on same-session repeats at one Philips site (all 5 people) and on double runs of 1 and 2 people at one Siemens site. The sidecars carry no acquisition date or time, device serial number, software version or inversion time, so the device definition of section 4c (device includes software version) cannot be applied here and time of day cannot be a covariate.
- One site (IOWA) has three visits (2, 5 and 3 people). Decided 2026-12-07: they are treated as one site; visit is not modelled, because the interval between visits and the identity of the scanner cannot be checked. The between-site SD is estimated over the 8 sites; the repeat visits feed the person:site and residual components.
- RQ5 also tests, per category, which source dominates (2.1), and for the bone category whether skull scale accounts for the geometric part of the device offset.
- Secondary, exploratory: the same test with one dataset left out at a time. The components are estimated without dataset X, and the predicted total error is compared with the observed one on X by the same 95% interval rule. These datasets were already seen, so the results are descriptive and do not confirm or refute RQ5.

| Left out | Change tested | Can the test be formed? |
|---|---|---|
| ON-Harmony | repeat, device (RQ1, RQ2a) | yes, once it is segmented; 20 people, bootstrap over people |
| SRPBS traveling subjects | device (RQ2a) | yes, with limits: site, scanner model and protocol are confounded, and the release has no repeats on one scanner, so repeatability comes from other datasets |
| SIMON | repeat, device | partly: one person, so the interval is a bootstrap over scanners and not over people; software version (RQ2c) and 1.5 T (RQ2d) are estimated mainly on SIMON and cannot be predicted without it |
| MyConnectome | repeat (RQ1) | partly: one person, one main device; the interval is a bootstrap over sessions; a single component, not a sum |
| Maclaren ds000239 | repeat (RQ1) | yes after download; a single component, not a sum; 3 people |
| MR-ART | motion (RQ3) | no: it is the only motion dataset in hand, so nothing is left to estimate the component; possible only after ds004332 is downloaded and segmented |
| any | field strength (RQ2d), modality (RQ2e) | no: one source or none |

### 2.4 Old hypotheses mapped onto the questions

| v0.10 | Content, thresholds unchanged | Now |
|---|---|---|
| H1, method floor | Rotation floor (1, 3, 5 degrees, longitudinal stream where available) for FreeSurfer 7.4, FreeSurfer 8 and FastSurfer is smaller than the cross-scanner within-subject SD. PROPOSED: ratio >= 3 in 9 of 12 subcortical structures | RQ1 (floor), RQ4 (per method) |
| H2, longitudinal stream | FreeSurfer 7.4 base/long and FastSurfer longitudinal give lower within-subject CV than cross-sectional processing (Reuter 2012). PROPOSED: median ratio < 1 | RQ1 |
| H3, bone | Skull scale and residual after rigid registration vary more between scanners than within one; they measure scanner geometry | RQ2a, category 5 |
| H4, bone correction | Scaling brain volumes by skull scale lowers cross-scanner CV. PROPOSED: median reduction >= 20% | RQ2a, and the geometry part of RQ5 |
| H5, time scales | Ventricles vary more than deep grey matter over days and weeks (positive control); deep grey matter variation over years is dominated by scanner change | RQ1 |
| H6, harmonization | N4 + intensity normalization, HACA3 / SynthSR, ComBat and longitudinal ComBat lower cross-scanner SD | follow-up paper |
| H7, biology kept | Before vs after harmonization: SIMON age slope keeps its sign and CI; same person on another scanner stays closer than another person on the same scanner (identity ladder); an injected 2% and 5% hippocampal atrophy is still detected (Lu 2025); skull scale does not move. Meeting H6 but failing H7 = over-harmonization | follow-up paper |
| H8, motion | Volume error vs the still scan grows with MR-ART motion level and radiologist score (1-3) | RQ3 |

Correction methods (ComBat, an offset estimated on held-out traveling subjects, contrast correction) are tested in a separate follow-up paper, not here.

### 2.5 Secondary and exploratory analyses

- Lunar phase, Kp and site elevation (section 4c) are secondary analyses and stay negative controls. Time of day stays a covariate for ventricular volumes in RQ1.
- Exploratory, foundation models: BrainFM (segmentation), AnatCL (positive control), BrainIAC (unstable reference), nnFoundation if weights are available [CONFIRM], untrained network (negative control). First reproduce the published ON-Harmony order (AnatCL 0.97 > BrainIAC 0.45; Navarro-Gonzalez 2026), then test the 1.5T 5 mm scan, 3D-IR and MR-ART.

## 3. Data (no new acquisitions)

- Author's own brain: 2018 GE 3T 1 mm, 2022 Siemens 1.5T 5 mm, 2024 Philips 1.5T 3D-IR. Own consent.
- SIMON: 1 person, 73 sessions, 17 years. Public, terms [CONFIRM].
- SRPBS traveling subjects: 9 people, several sites. Restricted, ATR agreement [CONFIRM use].
- ON-Harmony: 20 healthy, 8 scanners, 3 vendors. CC0.
- MyConnectome: 1 person, months. CC0.
- MR-ART: 148 healthy, 3 motion levels, scores by 2 neuroradiologists. CC0.
- Maclaren test-retest, OpenNeuro ds000239: 3 people, 40 scans each (Maclaren 2014, doi:10.1038/sdata.2014.37). CC0. Not downloaded. Scanner and field strength [CONFIRM].
- Traveling Human Phantom, OpenNeuro ds000206: 5 people, 8 centres (Magnotta 2012, doi:10.1089/brain.2012.0112, a diffusion paper). CC0. Downloaded 2026-12-06, T1w only (67 files), not segmented; held out for RQ5. T1w protocol in the paper [CONFIRM].
- Deliberate head motion, OpenNeuro ds004332: 22 healthy adults, still and motion scans. CC0. Not downloaded. Preprint psyarxiv.com/vzh4g [CONFIRM].
- ADNI 1, pairs at 1.5 T and 3 T: by application, data use agreement; not downloaded; local script only [CONFIRM access].
- Paired CT and MRI of the same person: dataset not chosen, licence not checked.

## 4. Measures and analysis

- Volumes: the six categories of section 2.1, which hold the 12 subcortical structures, lateral ventricles, TIV and 9 cortical ROIs (DKT) of v0.10 plus whole brain, CSF, the three SAMSEG head volumes and the three vessel measures. Bone: skull similarity scale and residual (mm) after rigid cranium registration.
- Primary: within-subject SD and CV%, MDC95 = 2.77 x SD. Secondary: ICC(2,1), Dice, surface Dice, HD95. Identity: within-subject cross-scanner distance / between-subject same-scanner distance.
- Mixed model per structure: volume ~ years + (1 | scanner) + (1 | session); site as factor for multi-subject data; with and without bone correction.
- Wilcoxon signed-rank, Benjamini-Hochberg q = 0.05, Cliff's delta; bootstrap 95% CI (2,000 resamples). n=1 results are descriptive.

## 4a. Two clinical questions need different precision

Reference targets, derived 2026-12-02 from data already seen (SIMON, MR-ART still scans). Descriptive, not pass/fail thresholds.

- Q1, change within one person over time. A constant scanner offset cancels on one scanner; after a scanner change it becomes noise. What matters is precision (SD of the measurement error).
- Q2, one scan against a population (centile or z-score). Between-person spread dominates; noise adds in quadrature and barely widens it. What matters is trueness (bias against the scanners and pipeline of the normative reference).

| Hippocampal volume | Q1: over time | Q2: one scan vs population |
|---|---|---|
| Effect to detect | AD minus controls 3.33 %/yr (Barnes 2009, doi:10.1016/j.neurobiolaging.2008.01.010) | volume below the 5th centile |
| Between-person SD, MR-ART n=148, one scanner, after age, age^2, sex, head size (mask volume) | not used | 6.4% |
| Measured, SIMON (n=1) | cross-scanner SD 3.0% (MDC95 8.3%, 2.5 yr of excess AD atrophy); same-session repeat SD 1.4% over all 9 pairs (MDC95 3.9%, 1.2 yr), about 0.5% over 8 pairs (MDC95 about 1.4%, 0.4 yr) without one GE MR750 pair whose two scans differ in contrast (TR 7.47 vs 7.38 ms, hippocampus 5.5% apart), so that pair is not a pure repeat | scanner-mean offsets SD 1.8% (0.28 z, false alarms at the 5th centile 8.6%); max-min 5.3% (0.82 z, 20.5%) |
| Target | detect in 1 yr: SD <= 1.2% (MDC95) or <= 0.84% (80% detection, 5% false alarm) | bias <= 0.6% (0.1 z, false alarms 6.1%); noise up to 2-3% tolerable |

- Limit of Q2: a person at the population median falls below the 5th centile after 10.5% loss (3.2 yr of excess AD atrophy), after 16.9% (5.1 yr) if starting at +1 SD. A scanner change makes Q1 (2.5 yr) about as slow as Q2.
- For Q2, uniform geometric scaling would cancel in a ratio to a same-scan size measure. Checked on SIMON 2026-12-02 (`analysis/precision_checks_now.py`): it holds for cortex (scanner-offset SD 2.15% raw, 1.73% / skull, 1.35% / brain) but not for hippocampus (1.79, 1.86, 1.62), amygdala (3.31, 3.30, 3.80) or lateral ventricles (5.87, 5.63, 6.77). The hippocampal scanner offset is mostly not geometric scale. In MR-ART a plain ratio to head size widens the between-person SD (7.2% vs 6.4% with head size as a covariate).
- Checked 2026-12-02 on data already seen: between-person SD 6.3-6.4% across covariate models; 33% of healthy MR-ART people have at least one of 12 structures below z = -1.645 (39% at the empirical 5th centile; 46% predicted if independent; median residual correlation 0.08); hippocampal motion error |HM - still| grows with the radiologist score (median 0.5-0.7% at score 1, n = 7 and 3, to 1.2% at score 3) and not with age or ventricle size within a score (healthy adults only); scanner-mean offsets correlate weakly across structures (median 0.06, 8 scanners; hippocampus with thalamus 0.66, with white matter 0.58).
- MDC95 gives 50% detection at a true change equal to MDC; 80% detection needs about 4 SD (2.8 x sqrt 2).
- Not yet in this precision setup: trueness against a reference (the closure test decomposes variance only; segmenter disagreement is bias); between-person spread of normal ageing rates (controls 1.41 %/yr, 95% CI 0.52-2.30); prevalence and positive predictive value; a panel threshold for many structures (calibrated empirically on healthy people, see the false-alarm rate above); error that changes with atrophy, white matter lesions and 5 mm clinical slices; correlated errors over time on one scanner (drift, software upgrades); scanner dependence of the head-size normalizer; short-term physiology (H5); no clinical decision threshold.
- Script: `analysis/precision_two_questions.py` (args: MR-ART 1.0.2 root, SIMON bone_vs_brain_all.tsv).

## 4b. Physics-simulation pilot (exploratory, 2026-12-03)

Purpose: size each physical error source alone, before the confirmatory runs. Descriptive; n = 5 people for the perturbations, so no tests.

Design. Five still MR-ART T1w (3 T, 1 mm; every 30th in sorted order, not chosen by appearance). Each source is applied alone to the same image: half-voxel shift (method floor: same anatomy, resampled), Rician noise at 2% and 5% of the 95th intensity percentile, a smooth multiplicative bias field of about +/-20%, and a radial gradient-nonlinearity displacement of 2 mm at 100 mm from the head centre (cubic in radius, capped at 120 mm). Magnitudes are pilot assumptions, not calibrated against phantoms. Segmented with FastSurfer 2.5.3 (seg-only) and SynthSeg robust (FreeSurfer 7.4.1). Change = 100 x log(V_perturbed / V_original), both hemispheres summed. For the distortion, the expected change of a perfect segmenter is computed independently from the displacement field (volume factor averaged over the unperturbed SynthSeg mask).

Measured, hippocampus, median (range) over 5 people:

| Source | SynthSeg | FastSurfer | Expected from physics |
|---|---|---|---|
| Half-voxel shift (method floor) | -0.05% (-0.97 to +0.04) | -0.25% (-0.58 to +0.29) | 0 |
| Noise 2% | -0.02% | +0.12% | not computed |
| Noise 5% | -0.51% (-1.22 to +0.61) | +0.42% (-0.31 to +1.73) | not computed |
| Bias field 20% | +0.05% | +0.03% | not computed |
| Distortion 2 mm at 100 mm | +0.75% (+0.61 to +0.92) | +1.06% (+0.69 to +1.25) | +0.85% |

- Distortion grows with distance from the head centre: cerebral cortex +4.25% (SynthSeg) and +4.62% (FastSurfer) against +4.76% expected; cerebral white matter +4.35% and +4.28% against +3.98%; lateral ventricles +2.02% and +2.12% against +2.03%. Mean distance from the head centre: hippocampus 29 mm, cortex 67 mm. Both segmenters follow the geometry.
- At these magnitudes no simulated source moves the hippocampus by more than about 2% in any person. Consistent with section 4a (the hippocampal scanner offset in SIMON is mostly not geometric scale); hypothesis, not tested: the cross-scanner hippocampal differences come from sources not simulated here (sequence contrast, field strength, slice thickness, vendor reconstruction filters, software version).
- SynthSeg QC score for hippocampus+amygdala was 0.85 in all six conditions, including the distortion that grew the cortex by 4%. A QC score near 1 does not rule out a volume bias.
- Input defect found and corrected: the first version of the shift and distortion inputs had negative intensities from cubic-spline resampling (minimum -140 to -213). FastSurfer then gave +3.6% to +7.7% hippocampus on the method-floor control (SynthSeg did not react); clipping at 0 removed it. All numbers above use the clipped inputs. Rule for the confirmatory runs: resampled images are clipped to the source range, and the method-floor control is checked to be near zero before any other condition is read.

M4Raw (0.3 T, 2D T1, 5 mm slices with 1 mm gap; 30 people of the validation subset; three back-to-back repetitions without repositioning; SynthSeg robust on each repetition and on magnitude means of 2 and 3). Measured:

| Structure | Within-person SD over 3 repetitions | MDC95 |
|---|---|---|
| Hippocampus | 2.32% | 6.4% |
| Amygdala | 2.83% | 7.8% |
| Putamen | 2.37% | 6.6% |
| Thalamus | 1.65% | 4.6% |
| Lateral ventricles | 1.60% | 4.4% |
| Cerebral cortex | 0.28% | 0.8% |

- This is repeatability on one machine with no repositioning (noise plus motion between repetitions); it gives no estimate of scanner offsets. For comparison: the idealized partial-volume floor at 5 mm slices is 1.62% for the hippocampus, and the SIMON same-session repeat at 3 T without the GE pair is about 0.5% (n = 1).
- In 8 of 30 people two repetitions differ by more than 5% in hippocampal volume. SynthSeg QC scores were 0.78 to 0.82 and did not track this disagreement (Spearman 0.08, p = 0.67).
- Averaging three repetitions shifts some volumes systematically against the mean of the single-repetition volumes: putamen +2.0% (IQR 1.5 to 3.4), lateral ventricles +1.1%, cerebral white matter -0.6%; hippocampus +0.9% but not consistent (IQR -0.4 to +2.0). Higher SNR and blur from motion between repetitions are not separated.
- Orientation: M4Raw headers carry no patient position; slice and anterior-posterior directions were fixed on an orientation QC sheet; left and right cannot be told apart, so only bilateral sums are reported.

Scripts: `analysis/perturb_pilot.py` (with `clip0`), `analysis/m4raw_to_nifti.py`, `analysis/pilot_volumes.py`, `analysis/pilot_distortion_expected.py`, `analysis/pilot_seg_qc.py`. Outputs and QC sheets: `data/datasets/neuroimaging/mr-art-ds004173/1.0.2/derived/perturb_pilot_v2_clip0_seg_v1/` and `data/datasets/neuroimaging/m4raw/1.6/derived/t1_nifti_avg_v1_synthseg_v1/`.

## 4c. Negative-control exposures: lunar phase, geomagnetic activity, site elevation (exploratory, 2026-12-03)

Purpose: three exposures that people ask about and that should not move a T1w brain volume. They serve as negative controls for the error budget: if the pipeline reports an "effect" of the Moon, the same pipeline can report a spurious effect of anything else that varies with the scan date. Time of day is the positive control, because a diurnal brain-volume change of a few tenths of a percent is published (Nakamura 2015, doi:10.1016/j.neuroimage.2015.05.077).

Expected size (estimates from physics, not measured):

| Exposure | Route | Estimate for a T1w volume |
|---|---|---|
| Lunar phase | tidal acceleration 1.1e-7 g, 2.6e-15 g across the head | none; an indirect route through sleep is a hypothesis (Cajochen 2013, doi:10.1016/j.cub.2013.06.029) |
| Geomagnetic storm | 100 to 500 nT = 0.03 to 0.17 ppm at 3 T = 4 to 21 Hz | a uniform frequency shift moves the image and does not change a volume; it is relevant for EPI (phase-encode bandwidth 20 to 31 Hz per pixel) and spectroscopy |
| Site elevation | air pressure 89.5 kPa at 1045 m, air susceptibility change about -0.04 ppm | none for the scanner; acute hypoxia changes brain volume by about 0.5% at 12% oxygen (Kallenberg 2007, doi:10.1038/sj.jcbfm.9600404), which is physiology of the person, not of the site |

All three are at or below 0.1% for hippocampal volume, under the 0.84% target of section 4a. No MRI study against lunar phase or geomagnetic indices was found (search 2026-12-03).

What reaches the scanner. Gravitational-wave detectors record their environment continuously in order to subtract it from the signal: magnetic fields, ground vibration, tides. These, and not the astrophysical signals themselves, are the channels that also reach an MRI scanner. Magnetic disturbances (storms, 100 to 500 nT) are in the table above: relevant for fMRI and spectroscopy, not for volumes. Tides are in the table above: no effect. Ground vibration and seismic activity were neither estimated nor tested here; vendors limit floor vibration at installation, and scan dates could be compared with open seismic catalogues.

How vendors handle it [CONFIRM, read by a subagent, not re-read by the author]: site-planning documents limit field disturbance from moving metal (GE: 560 nT peak to peak at isocentre, the same order as a storm) and say nothing about the geomagnetic field or air pressure; an actively shielded magnet is described as practically transparent to external field changes (Bruker patent US 6,369,464). GE derates room temperature by 1 degree C per 300 m between 2000 and 2600 m. So a storm-size field change is plausible inside the bore; this matters for the frequency, not for a volume.

Design (fixed before the exposures were joined to the volumes):

- Data: SIMON and MyConnectome, FastSurfer volumes already computed. Scan dates are real in both (SIMON: 1 Sunday and no Saturday among 85 scans; MyConnectome: Monday, Tuesday, Thursday). SRPBS has no calendar dates and is not used.
- Exposures: illuminated fraction of the Moon at 18:00 UTC of the scan date (Meeus series, checked against NASA tables); maximum Kp in the 27 h before the scan (GFZ, Matzka 2021, doi:10.1029/2020SW002641; site time zones partly assumed), with the daily maximum as a sensitivity run; hour of scan.
- Model per dataset: 100 x log(volume) ~ device group + years + hour + exposure; device group = scanner serial, voxel size and software version; groups with at least 2 sessions. Datasets pooled by inverse variance.
- Outcome: hippocampus (primary); amygdala, thalamus, cortex, white matter, lateral ventricles (secondary). Contrasts: new to full Moon, Kp 1 to 6, 8 h of the day.
- Reading: two one-sided tests against +/-1.2% (and +/-0.6%), 90% CI; Benjamini-Hochberg q = 0.05 over 18 tests. A null is claimed only when equivalence is shown.
- QC before the join: overlays of the 3 lowest, 2 typical and 3 highest hippocampal residuals; no scan excluded. The largest residuals (-5.2% to +3.5%) sat on one device with a visible contrast change over the years; adding software version to the device group lowered the SIMON residual SD from 2.07% to 1.20% (n 55 to 41); an arbitrary split by date would lower it similarly (see the follow-up checks), so this is a variance-reduction choice, not evidence about software.

Measured (SIMON 39 sessions in 14 device groups, MyConnectome 17 sessions; one segmenter):

| Hippocampus | Effect | 90% CI | p | Equivalence within 1.2% |
|---|---|---|---|---|
| New to full Moon | +1.07% | +0.17 to +1.98 | 0.052 (q = 0.31) | not shown (p = 0.41) |
| Kp 1 to 6 | -0.71% | -1.99 to +0.57 | 0.36 | not shown (p = 0.26) |
| 8 h later in the day | -0.22% | -1.42 to +0.98 | 0.77 | not shown (p = 0.09) |

- No exposure passes the multiple-testing threshold, and equivalence is not shown for the hippocampus either: the data cannot exclude 1.2%. The run is underpowered, not negative.
- The Moon estimate is fragile: in SIMON it falls from +1.55 +/- 0.69 to +0.66 +/- 0.52 without the two largest residuals (permutation p = 0.061), and MyConnectome gives +0.19 +/- 0.94. Read as noise until replicated.
- Kp: only 2 sessions per dataset have Kp of 5 or more, so the storm contrast is an extrapolation.
- Equivalence within 1.2% is shown only for white matter (Moon p = 0.034, Kp p = 0.023).
- Positive control: lateral ventricles +7.4% per 8 h pooled (90% CI 5.3 to 9.4); SIMON alone +5.6 +/- 2.0% (p = 0.009). The MyConnectome value (+8.6%) rests on one morning scan and is not trusted alone. The effect is observed; its cause is not established.
- Site elevation was not tested: it is confounded with scanner in SIMON (each site is one elevation), elevations are unverified, and power is near zero. A testable version is barometric pressure by date from weather archives.

Follow-up checks (exploratory, 2026-12-03, design written before the runs; same volumes, one segmenter):

- Head position, SIMON, 41 sessions in 15 device groups. Position = centroid of the hippocampus in scanner coordinates, read from the segmentation; predictor = squared distance from the coordinate origin, added to the model above. Measured: the hippocampus lies 5 to 91 mm from the origin (median 17 mm); inside a device group the distance varies with SD 6.6 mm (largest deviation 19 mm). No structure depends on it: hippocampus -0.004 +/- 0.035% per 100 mm^2 (p = 0.92), which is -0.006% over the within-group interquartile range; the largest is cortex, -0.15% (p = 0.30). Assumption, not verified per vendor: the coordinate origin is the magnet isocentre. Head tilt was not measured.
- Software version, SIMON, 55 sessions. F test of device + years against device x software version + years. Measured:

| Structure | Residual SD, device | Residual SD, device and software | p |
|---|---|---|---|
| Hippocampus | 2.16% | 1.28% | < 0.001 (q = 0.0002) |
| Amygdala | 2.36% | 1.78% | 0.005 |
| Thalamus | 1.84% | 1.40% | 0.006 |
| Cortex | 1.55% | 1.33% | 0.055 |
| White matter | 0.85% | 0.75% | 0.069 |
| Lateral ventricles | 3.37% | 2.92% | 0.061 |

  Five devices changed version, 11 transitions; the largest step is +6.4% in the hippocampus on one Philips Achieva (3 sessions before, 5 after). This test does not single out software. On that Achieva (13 sessions, 7 versions), 75% of the 924 ways to cut the sessions by date into 7 consecutive blocks give an F at least as large as the software boundaries (median F 12.4 against 7.0 observed). What is measured: on one device the hippocampal volume changes in steps over time. In favour of a version effect, descriptively: pairs of sessions on the same device and version differ by a median of 0.8 to 1.1% at any interval up to more than 2 years (35 pairs beyond 3 months), pairs across versions by 2.2 to 7.2% (70 pairs); but without the Achieva only 6 cross-version pairs remain (1.2 to 2.5%), and pairs are not independent. The cause is not established: software, protocol, coil, service, the person, or the segmenter reacting to a contrast change.
- Day state, MyConnectome, 17 sessions. Spearman correlation of the volume residual (device group, years, hour removed) with blood pressure and pulse after the scan, sleep quality, weight, alcohol the evening before and outdoor temperature. Measured: nothing passes Benjamini-Hochberg (all q = 0.86); the largest is lateral ventricles with sleep quality, rho = +0.49 (p = 0.074, n = 14). Not testable: haemoglobin (no blood draw on T1w days), recorded sleep duration (6 sessions), fasting days (weekday coding is mixed). Too few sessions to read as a null; the time-of-day effect on the ventricles stays unexplained.

- Per-axis skull scale, SIMON, 54 scans accepted by the skull-cap run, 11 scanners. Question: is the scanner offset of the hippocampus a linear scaling that differs by axis, which one isotropic scale cannot remove? Same skull cap shell, reference scan, metric and optimiser as the skull-cap run, with a 12-parameter affine fit in place of the similarity fit; volume correction = det of the matrix, median of three seeds. Method control on the reference with known scaling, run first: det returned within 0.02 to 0.08% and axes within 0.0007, where scale cubed is wrong by 3 to 5% under per-axis scaling. Measured: the three seeds agree within 0.006 in det on 64 of the 85 fitted scans (54 of the 55 accepted by the skull-cap run); anisotropy has median 1.4%, 90th percentile 2.3%, maximum 6.8%. SD of scanner means (8 scanners with two or more scans), uncorrected / scale cubed / det: hippocampus 1.79 / 1.86 / 1.87%, cortex 2.15 / 1.73 / 1.87%, white matter 1.47 / 1.90 / 1.76%, amygdala 3.31 / 3.30 / 3.60%, thalamus 3.89 / 4.12 / 3.98%, lateral ventricles 5.87 / 5.63 / 5.96%, all brain labels 1.33 / 1.32 / 1.29%. The per-axis correction does not lower the hippocampal offset. Limit: the two skull estimates of the same quantity agree poorly (correlation 0.63, SD of the difference 0.98%, against an SD of about 1.1% for either), so the noise of a skull-based scale on real scans is of the size of the effect it corrects. On the QC sheet (six scans by a fixed rule) the affine fits follow the reference skin outline; the rigid start misses visibly on the two scans of highest anisotropy, and the difference maps show contrast differences between scanners. Not established: whether the skull fit across scanners measures geometry or partly contrast (the control used one contrast), and what causes the hippocampal offset. Not tested: nonlinear distortion.

- Image contrast, SIMON, 55 scans accepted by the skull-cap run, 12 scanner models. Question: does the hippocampal volume follow the image contrast of the scan? Intensity ratios are medians in the conformed image inside the FastSurfer masks eroded by one voxel: hippocampus / white matter within 10 mm of it (local tissue contrast), white matter near the hippocampus / all white matter (smooth shading), hippocampus / all white matter, lateral ventricles / all white matter, cortex / all white matter. Per measure: Spearman correlation of scanner means, the same within scanner models after removing the model mean (51 scans), and the SD of scanner means after a linear fit that never saw the predicted scanner model (leave one model out). Measured, hippocampus, uncorrected SD of scanner means 1.79%: local tissue contrast rho 0.87 between and 0.84 within (both p < 0.001), SD 0.92% (single scans 3.04 to 1.34%); ventricles / white matter 0.83 and 0.67, SD 0.97%; hippocampus / all white matter 0.71 and 0.74, SD 1.40%; shading 0.37 (p 0.24) and 0.50, SD 2.75%; cortex / white matter 0.43 (p 0.17) and 0.20 (p 0.16), SD 1.97%. The volume is larger where the hippocampus is closer in brightness to the white matter. Thalamus follows cortex / white matter instead (rho 0.94 between, SD 3.89 to 2.14%). On the scatter the relation is carried mainly by three groups: early Philips Achieva scans (ratio 0.55, about -6%), GE MR750 (0.64 to 0.69, -6 to +2%) and the remaining scanners (0.72 to 0.78, 0 to +6%); inside the last group the slope is weak. The Achieva step of the software check falls on 2014-03-14, where bandwidth (241 to 228), local contrast (0.55 to 0.75), shading (0.98 to 1.14) and hippocampal volume (about -5.5% to between +1.5 and +6%) change together, so that step coincides with an acquisition change. Limits: the hippocampal brightness comes from the mask whose volume is tested, and a mask that takes in white matter becomes both brighter and larger; one person, one segmenter; 24 structure-by-measure combinations without multiplicity correction; the leave-one-out fit is exploratory. Not established: whether contrast causes the volume difference, and through what (the segmenter, or a boundary that is drawn differently). Checks that would separate these, not run: brightness in a fixed mask carried over from the reference scan, a second segmenter, a synthetic contrast change on one scan.

- Image contrast, replication on the SRPBS traveling subjects and on MyConnectome. Same measures and tests as the SIMON check; the volume is the log difference to the mean of the same person. SRPBS: of the 143 scans in the release, 44 are repeated copies of one image inside a person (the five cycles of one site and a second site carry one identical image per person) and 4 are one image assigned to two people at two sites; these were removed before the test, which leaves 95 scans, 9 people, 11 sites (7 to 9 scans each). Measured, hippocampus, uncorrected SD of site means 2.23%: local tissue contrast rho 0.70 between sites (p = 0.016) and 0.50 within sites (p < 0.001), SD after the leave-one-site-out fit 1.80% (single scans 2.83 to 2.39%); ventricles / white matter 0.61 (p = 0.047) and 0.34 (p < 0.001), SD 1.42%; cortex / white matter 0.65 (p = 0.029) and 0.48 (p < 0.001), SD 1.66%; hippocampus / all white matter 0.36 (p = 0.27) and 0.31, SD 2.47% (worse than uncorrected); shading -0.18 (p = 0.59) and -0.24 (p = 0.020), SD 2.54% (worse). The direction is that of SIMON (larger volume where the hippocampus is closer in brightness to the white matter) and shading again does not help; the reduction by local tissue contrast is smaller (about a fifth, against a half in SIMON), and cortex / white matter, which did not predict the hippocampus in SIMON, does here. Thalamus with cortex / white matter: rho 0.53 between (p = 0.096) and 0.53 within, SD 4.85 to 4.22%. Lateral ventricles with ventricles / white matter: rho -0.70 between (p = 0.017), SD 6.16 to 4.11%. On the scatter the relation between sites is carried by few groups: one site is low in contrast and in volume on all its scans (hippocampus -3 to -6%, thalamus -11 to -15%), three scans of a second site lie with it, and one site is high (hippocampus up to +12.5%); among the remaining sites the slope is weak. On the QC sheet (five scans by a fixed rule) the masks lie on their tissues and the defacing does not reach the brain. MyConnectome: 22 sessions measured (one skipped, eroded hippocampus mask too small), 20 on one device and one each on two others. Inside that device no measure is associated with hippocampal volume (local tissue contrast rho -0.16, p = 0.49; all six p > 0.1); of the 36 structure-by-measure combinations three have p < 0.05 uncorrected (amygdala and white matter with shading, white matter with hippocampus / all white matter). The contrast range inside one device is narrow and there is no test between devices, so this is not read as a null. Limits: those of the SIMON check (brightness from the mask whose volume is tested, one segmenter, no multiplicity correction); in SRPBS site, scanner model and protocol are confounded, and the duplicate images come from the provider release. Not established: cause. Not run: ON-Harmony (20 people, 8 scanners), which has no segmentations yet.

Consequences for the error budget (hypotheses for the confirmatory runs):

- Step changes over time inside one device are an error source of their own (up to several percent in the hippocampus; whether software version causes them is open). Until that is settled, the device definition for the confirmatory runs includes software version, because repeats within one version are stable.
- Image contrast is a candidate source of the hippocampal scanner offset (SIMON, and weaker in the SRPBS traveling subjects; association only). The confirmatory runs record the local hippocampus / white matter ratio per scan, and the step changes inside a device are read against acquisition parameters before software version.
- A linear scale estimated from the skull, isotropic or per axis, does not remove the hippocampal scanner offset in SIMON; the budget row for scanner geometry cannot be closed with this correction for deep structures.
- Head position within the usual range of positioning needs no budget row for deep structures (SIMON, under the isocentre assumption).
- Time of day is a covariate for ventricular volumes.
- External field changes belong in the budget for fMRI and spectroscopy (frequency drift), not for T1w volumes.
- Lunar phase, Kp and elevation stay as negative controls; a confirmatory equivalence test at 1.2% needs many more sessions per device than the 56 used here.

Not done: fMRI frequency drift against magnetometer data, a second segmenter, barometric pressure, receive coil, gradient scale drift over years, image-quality measures as mediators.

Scripts: `analysis/placebo_exposures.py` (commands `qc` and `test`), `analysis/budget_followups.py` (commands `position`, `software`, `software_null`, `state`; outputs in `data/projects/brain-mri-segmentation-midl/budget_followups_v1/`), `analysis/simon_bone_affine.py` (commands `control`, `run`, `qc`, `compare`; outputs in `data/projects/brain-mri-segmentation-midl/bone_affine_v1/`), `analysis/simon_contrast_offset.py` (commands `measure`, `qc`, `test`; outputs in `data/projects/brain-mri-segmentation-midl/contrast_offset_v1/`), `analysis/contrast_offset_multi.py` (commands `measure`, `qc`, `test`; outputs in `data/projects/brain-mri-segmentation-midl/contrast_offset_srpbs_v1/` and `contrast_offset_myc_v1/`, local only). Outputs and QC sheets: `data/projects/brain-mri-segmentation-midl/placebo_exposures_v1/`. Kp index: `data/datasets/geophysics/gfz-kp-index/retrieved-2026-12-03/`.

## 5. Rules

- Failed runs are reported with their cause (the 2024 3D-IR scan already fails FreeSurfer Talairach).
- Visual QC sheets before any full run; preprocessing fixed here and not changed after results.
- If the method floor is not below the cross-scanner SD for a segmenter (H1, now RQ1 and RQ4), the MIDL scanner-effect claim is withdrawn for that segmenter. If skull scaling does not lower cross-scanner CV (H4, now RQ2a and RQ5), bone is reported as a negative result. If RQ5 is refuted, the budget is reported as incomplete, with the size of the gap. The over-harmonization rule (H7: if all methods fail it, cross-scanner monitoring needs acquisition harmonization) moves to the follow-up paper with the correction methods.

## 6. Ethics and compute

Public or licensed data under their terms plus the author's own scans; SRPBS only as its agreement allows [CONFIRM ethics wording with Maastricht]. Compute on local machines and GCP.

## 7. Notes added after the freeze (tag prereg-v0.14)

The text above is unchanged since the tag.

### 7.1 RQ5: source of the predicted value, 2026-12-08, written before any THP volume was read

Section 2.3 does not say which dataset supplies the "device component" and the repeatability. Decided by the author on 2026-12-08:
- Primary prediction, per structure: sqrt(scanner variance + residual variance) of the REML model on ON-Harmony, all 8 scanners (`onharmony_variance_components.tsv`, run of 2026-12-07). Hippocampus: scanner 3.10%, residual 0.92%, predicted 3.23%.
- Sensitivity analyses, reported whatever the primary result: (a) ON-Harmony without the GE MR750 (hippocampus 1.34%); (b) the SRPBS spread of site means as device term with the ON-Harmony residual as repeatability. Two SRPBS hippocampus spreads exist (2.23% and 2.78%) and the difference is not yet explained, so both are reported until it is. Update 2026-12-09, explained: 2.23 % is SD of site means of 100 ln offsets on 95 scans (Table 2); 2.78 % is SD of percent offsets on 99 scans (budget_covariance_v1, raw table with the 4 shared-image scans the appendix removes). Scan set ~0.55 points, log vs percent 0.02-0.06; the paper value is 2.23 %. Source: changes_v11.md, commit f6bf32f.
- The values were known when this choice was made. No THP segmentation volume was read.

Section 2.3 also words the interval in two ways ("95% prediction interval" in the criterion, "95% interval by bootstrap over the 5 people" in the model). Reading used: the interval is the percentile bootstrap over the 5 THP people of the observed SD, sqrt(site + person:site + residual); RQ5 is confirmed if the predicted value lies inside it.

### 7.2 Scope change, 2026-12-08

RQ2d (1.5 T against 3 T) and RQ2e (modality) move to future work (author's decision).

### 7.3 Deviation: two GPU models for the THP segmentations, 2026-12-08

- sub-THP0005 DART1 run-04, DART1 run-05 and UW1 run-01 were segmented on an NVIDIA L4, the other 62 THP scans on a T4 (no T4 capacity was available when the interrupted run resumed). Container image and FastSurfer flags were the same. Of these three, only UW1 run-01 enters the primary test; the two DART1 runs have 0.6 mm voxels and are excluded.
- Control: sub-THP0005 CCF1 run-01 was segmented on both cards. 362 of 1,120,160 labelled voxels (union of the two runs) differ; hippocampus Dice is 0.99989 (left) and 0.99948 (right).
- Repeatability on the same card was not measured, so the difference is not attributed to the card.
