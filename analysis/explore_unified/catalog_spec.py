"""Feature catalog specification (explore 4): one entry per feature or per-structure feature family.

Each entry: pattern (feature name; '<s>' expands over STRUCTS), family, definition, rationale (physics or design),
source key (resolved against the verified reference list; 'physics' = our own reasoning, no literature claim;
'design' = study design / metadata, no literature claim). keep/drop is decided from the smoke set in
catalog_build.py (rules there) plus the manual overrides here.
"""
STRUCTS = ["hippocampus", "amygdala", "thalamus", "caudate", "putamen", "pallidum", "lat_vent"]
TABLE_STRUCTS = ["hippocampus", "amygdala", "thalamus", "caudate", "putamen", "pallidum", "cortex", "white_matter",
                 "lateral_ventricles_incl_inf"]

S = []


def add(pattern, family, definition, rationale, source, override=None):
    S.append(dict(pattern=pattern, family=family, definition=definition, rationale=rationale, source=source,
                  override=override))


# ------------------------------------------------------------------ subject
add("age", "subject", "Age in years (participants.tsv)", "Atrophy and contrast change with age; age-related GM/WM contrast loss can shift tissue boundaries", "Westlye2009")
add("sex", "subject", "Sex (participants.tsv)", "Head size and structure volumes differ by sex; confounds head-size effects", "design")
add("age_missing", "subject", "1 if age not available", "Missingness indicator; datasets without age cannot enter age-adjusted models", "design")
# ------------------------------------------------------------------ acquisition metadata
add("vendor_norm", "acquisition", "Vendor (siemens/ge/philips)", "Vendor-specific reconstruction, filtering, coil combination and intensity scaling", "Jovicich2009")
add("model_norm", "acquisition", "Scanner model, normalised spelling", "Hardware generation (gradients, coils, RF chain)", "Jovicich2009")
add("field_T", "acquisition", "Nominal field strength (T)", "SNR, T1 contrast and B1 inhomogeneity scale with field", "Jovicich2009")
add("sc_b0_true_T", "acquisition", "True B0 from the DICOM imaging frequency / 42.577 MHz/T", "Nominal 3 T is 2.89 T on Siemens and 3.0 T on GE/Philips: a physical difference hidden behind the same label", "physics")
add("scanner_software", "acquisition", "Software version string", "Reconstruction and filtering change between releases", "Jovicich2009")
add("sw_ordinal_within_vendor", "acquisition", "Within-vendor ordinal parsed from the version string (heuristic; release dates not verified)", "Lets software age enter a model as a number inside a vendor", "design")
add("coil", "acquisition", "Receive coil name", "Coil sensitivity profile drives bias field and noise maps", "physics")
add("coil_channels", "acquisition", "Channel count parsed from the coil name (empty when the name does not state it)", "More channels: higher peripheral SNR, stronger receive bias, non-Rayleigh background", "physics")
add("sc_coil_element_groups", "acquisition", "Number of active coil element groups (Siemens ReceiveCoilActiveElements)", "Which coil elements were on (head only vs head+neck)", "physics")
add("sc_coil_neck_elements_on", "acquisition", "1 if neck/spine elements were active", "Changes the inferior receive profile (brainstem, cerebellum, temporal lobes)", "physics")
add("tr_s", "acquisition", "Repetition time (s)", "Sets T1 weighting with TI and flip angle", "design")
add("te_s", "acquisition", "Echo time (s)", "T2* weighting and susceptibility near air-tissue boundaries", "design")
add("ti_s", "acquisition", "Inversion time (s)", "Sets GM/WM/CSF contrast in MPRAGE-type sequences", "design")
add("ti_over_tr", "acquisition", "TI / TR (MPRAGE-type only)", "Contrast regime summarised across vendors whose TR definitions differ", "physics")
add("flip_deg", "acquisition", "Flip angle", "T1 contrast", "design")
add("pixel_bw_hz", "acquisition", "Pixel bandwidth (Hz/px), table", "SNR (lower bandwidth, higher SNR) and chemical-shift / distortion size", "physics")
add("sc_pixel_bw", "acquisition", "Pixel bandwidth from the sidecar", "Same as pixel_bw_hz; used where the table lacks it", "physics")
add("accel_inplane", "acquisition", "Parallel-imaging acceleration (table)", "g-factor noise amplification, spatially varying noise", "physics")
add("sc_accel_inplane", "acquisition", "Parallel-imaging acceleration (sidecar)", "As accel_inplane", "physics")
add("sc_pct_sampling", "acquisition", "PercentSampling (78.5 = elliptical k-space)", "Elliptical scanning drops k-space corners: lower effective resolution in oblique directions", "Bernstein2001")
add("sc_pct_phase_fov", "acquisition", "Phase FOV percent", "Rectangular FOV changes resolution along PE and the wrap risk", "physics")
add("sc_partial_fourier", "acquisition", "Partial Fourier fraction", "Missing k-space fraction, blur and ringing along that axis", "physics")
add("sc_acq_matrix_pe", "acquisition", "Acquired PE matrix", "Nominal acquired resolution along PE", "physics")
add("sc_pe_interp_ratio", "acquisition", "Reconstructed / acquired PE matrix", "> 1 means interpolation (zero filling) in reconstruction", "physics")
add("sc_pe_dir", "acquisition", "Phase-encode direction (BIDS)", "Direction of motion ghosts and wrap", "physics", "keep_meta")
add("sc_inplane_pe_dicom", "acquisition", "In-plane PE direction (ROW/COL)", "As sc_pe_dir where BIDS direction is missing", "physics", "keep_meta")
add("sc_imgtype_ND", "acquisition", "1 if DICOM ImageType has ND (no gradient-distortion correction)", "Uncorrected gradient non-linearity rescales tissue away from isocentre", "Jovicich2006")
add("sc_imgtype_DIS", "acquisition", "1 if ImageType has DIS2D/DIS3D (distortion corrected)", "Complement of ND; corrected and uncorrected reconstructions differ in ROI volume", "Thaler2023")
add("sc_imgtype_NORM", "acquisition", "1 if ImageType has NORM (Siemens prescan normalise)", "Receive-profile normalisation changes the bias field the segmenter sees", "Schmitt2021")
add("sc_txrefamp", "acquisition", "Siemens transmit reference amplitude (V)", "Transmit calibration: proxy for coil loading (head/body size, position)", "physics")
add("sc_sar", "acquisition", "SAR reported in the sidecar", "Body-loading proxy", "physics", "drop_coverage")
add("sc_dwell_s", "acquisition", "Dwell time (s)", "Readout bandwidth; only ds004332 has it", "physics", "drop_coverage")
add("sc_imaging_freq_mhz", "acquisition", "Imaging frequency (MHz)", "Raw form of sc_b0_true_T", "physics", "redundant")
add("sc_recon_matrix_pe", "acquisition", "Reconstructed PE matrix", "Input to sc_pe_interp_ratio", "physics", "redundant")
add("sc_conversion_sw", "file", "dcm2niix version", "Conversion software can change scaling and orientation handling", "design", "keep_meta")
add("sc_present", "file", "1 if a BIDS sidecar exists", "Coverage indicator", "design", "keep_meta")
add("sc_has_imagetype", "file", "1 if ImageType present in the sidecar", "Coverage indicator for the ImageType flags", "design", "keep_meta")
# ------------------------------------------------------------------ geometry / sampling
for c, d in (("vox_x_mm", "Voxel size x"), ("vox_y_mm", "Voxel size y"), ("vox_z_mm", "Voxel size z"),
             ("voxel_vol_mm3", "Voxel volume"), ("anisotropy", "max/min voxel size"),
             ("matrix_x", "Matrix x"), ("matrix_y", "Matrix y"), ("matrix_z", "Matrix z"),
             ("fov_x_mm", "FOV x"), ("fov_y_mm", "FOV y"), ("fov_z_mm", "FOV z")):
    add(c, "geometry", d + " (native image)", "Sampling sets partial-volume size at every boundary", {"voxel_vol_mm3": "Han2006", "anisotropy": "Wonderlick2009"}.get(c, "physics"))
add("orientation", "geometry", "Axis code of the native array", "Slab and PE axes relative to anatomy", "design", "keep_meta")
add("slice_axis_world", "geometry", "World axis of the thickest voxel dimension ('iso' when anisotropy < 1.2)", "Direction of the largest partial-volume blur", "physics", "keep_meta")
add("geometry_source", "file", "Where geometry came from (raw NIfTI / orig/001.mgz)", "File-history rival explanation", "design", "keep_meta")
add("native_is_mgz", "file", "1 if the native image is FastSurfer's orig/001.mgz copy", "File-history rival", "design")
# ------------------------------------------------------------------ noise
add("sigma_rayleigh", "noise", "Background sigma from the second moment, Rayleigh model", "Thermal noise of the magnitude image", "Gudbjartsson1995")
add("sigma_mad", "noise", "Background sigma from the median, Rayleigh model", "Robust version of sigma_rayleigh", "Gudbjartsson1995")
add("sd_air", "noise", "SD of all air voxels (MRIQC-style)", "Validated against MRIQC (rho 0.87, 37 MR-ART scans)", "Esteban2017")
add("sigma_ratio_mean_median", "noise", "sigma_rayleigh / sigma_mad", "1 for pure Rayleigh noise; > 1 when ghosts or structure contaminate the background; background-noise estimates are biased with multichannel coils and parallel imaging", "Dietrich2007")
add("bg_moment_ratio", "noise", "E[M]^2 / E[M^2] of non-zero background", "pi/4 for Rayleigh; rises towards 1 for non-central chi (multi-coil SoS), falls with heavy tails", "AjaFernandez2011")
add("bg_L_eff", "noise", "Effective coil count L from bg_moment_ratio under a central chi(2L) model", "Reconstruction / coil-combination fingerprint", "Constantinides1997")
add("bg_skew", "noise", "Skewness of non-zero background", "Shape of the noise distribution (Rician vs nc-chi vs artefact tail)", "physics")
add("bg_kurt", "noise", "Excess kurtosis of non-zero background", "Heavy tails: ghosts, spikes, structured background", "Esteban2017")
add("bg_ks_rayleigh", "noise", "KS distance of background to Rayleigh(sigma_mad)", "Goodness of fit of pure noise; analogue of QI2", "Mortamet2009")
add("sigma_immerkaer_wm", "noise", "Immerkaer Laplacian noise estimator inside eroded WM", "In-tissue noise; works when the background is zero-filled", "Immerkaer1996")
add("sigma_immerkaer_air", "noise", "Immerkaer estimator in non-zero air", "Background noise by the same estimator", "Immerkaer1996")
add("noise_wm_over_air", "noise", "sigma_immerkaer_wm / sigma_immerkaer_air", "> 1: central noise amplification (g-factor) or tissue texture; vendor fingerprint", "physics")
add("snr_wm_immerkaer", "noise", "mu_wm / sigma_immerkaer_wm", "SNR not confounded by bias-field spread inside WM", "physics")
add("bg_sigma_octant_cov", "noise", "CoV of background sigma over 8 octants around the head", "Spatially non-stationary noise (coil profile, parallel imaging)", "AjaFernandez2015")
add("bg_octants_used", "noise", "Octants with enough non-zero air", "Coverage of the octant estimate", "design", "redundant")
for a in range(3):
    add(f"bg_noise_corr_ax{a}", "noise", f"Lag-1 autocorrelation of background along array axis {a}", "Correlated noise = filtering or interpolation along that axis", "physics")
    add(f"wm_corr_ax{a}", "noise", f"Lag-1 autocorrelation inside eroded WM along axis {a}", "Smoothness of tissue + noise; per-axis resolution", "physics")
add("bg_noise_corr_range", "noise", "max - min of bg_noise_corr_ax*", "Anisotropic filtering (e.g. along slab or PE)", "physics")
add("zero_frac_air", "noise", "Fraction of exact zeros in the air mask", "Vendor background masking, padding or defacing: the file, not the image", "physics")
# ------------------------------------------------------------------ contrast and intensity
for c, d, r in (("mu_wm", "Mean eroded WM intensity", "Scale; only ratios are comparable across files"),
                ("mu_gm", "Mean cortical GM intensity", "As mu_wm"), ("mu_csf", "Mean lateral-ventricle intensity", "As mu_wm")):
    add(c, "contrast", d, r, "physics", "redundant")
add("snr_wm", "contrast", "mu_wm / sd_wm (no INU correction)", "MRIQC agreement only 0.48: mixes bias field and noise", "Esteban2017")
add("snr_gm", "contrast", "mu_gm / sd_gm", "As snr_wm", "Esteban2017")
add("snrd_wm", "contrast", "Dietrich SNR: mu_wm / (sd_air * sqrt(2/(4-pi)))", "MRIQC agreement 0.58", "Esteban2017")
add("cnr", "contrast", "|mu_gm - mu_wm| / sqrt(sd_air^2 + sd_gm^2 + sd_wm^2)", "MRIQC agreement 0.69", "Esteban2017")
add("cjv", "contrast", "(sd_wm + sd_gm) / |mu_wm - mu_gm|", "Overlap of GM and WM intensities; MRIQC agreement 0.67", "Ganzetti2016")
add("gm_wm_contrast", "contrast", "(mu_wm - mu_gm) / (mu_wm + mu_gm), whole tissue", "Global T1 contrast", "physics")
add("csf_wm_contrast", "contrast", "(mu_wm - mu_csf) / (mu_wm + mu_csf)", "Ventricle edge contrast", "physics")
add("csf_gm_ratio", "contrast", "mu_csf / mu_gm", "CSF suppression; sets the cortex/CSF boundary", "physics")
add("wm2max", "contrast", "median WM / p99.95 of the head", "Bright fat / vessels relative to WM; MRIQC agreement 0.64", "Esteban2017")
for p in (1, 5, 25, 50, 75, 95, 99):
    add(f"brain_p{p:02d}_rel_wm", "contrast", f"Brain-intensity percentile {p} / WM median", "Shape of the brain histogram in WM units (Nyul-style landmarks)", "NyulUdupa1999")
add("brain_int_skew", "contrast", "Skewness of brain intensities", "Tissue-fraction and contrast mix", "physics")
add("brain_int_kurt", "contrast", "Excess kurtosis of brain intensities", "Bimodality of GM/WM", "physics")
add("wm_iqr_rel", "contrast", "WM IQR / WM median", "WM intensity spread: noise + residual bias + real tissue variation", "physics")
add("gm_iqr_rel", "contrast", "Cortex IQR / WM median", "GM spread incl. partial volume with CSF", "physics")
add("ashman_d_gm_wm", "contrast", "Ashman D between GM and WM intensities", "Separability of the two classes without air noise (works on zero-filled backgrounds)", "physics")
add("bhattacharyya_gm_wm", "contrast", "Bhattacharyya overlap of GM and WM histograms", "Probability mass a classifier cannot separate", "physics")
add("gwc_boundary", "contrast", "(WM - GM)/mean, medians in 1-voxel shells either side of the WM surface", "Contrast where the boundary is placed (Westlye-type)", "Westlye2009")
for lobe in ("frontal", "parietal", "temporal", "occipital"):
    add(f"gwc_{lobe}", "contrast", f"gwc_boundary restricted to the {lobe} lobe (DKT)", "Regional contrast differs with myelination and receive profile", "Westlye2009")
add("lc_<s>", "contrast", "Local contrast (core - outer shell)/(core + shell) of the structure, native grid", "Edge contrast at the boundary the segmenter must place", "physics")
add("bcnr_<s>", "contrast", "|core - shell| / sigma_immerkaer_wm", "Boundary CNR: detectability of the structure edge", "physics")
add("ambig_<s>", "metrology", "Fraction of boundary-shell voxels within 25 % of the contrast step from the midpoint", "Analogue of surface-determination uncertainty: how many voxels a threshold shift would flip", "Lifton2015")
# ------------------------------------------------------------------ bias field
add("inu_range", "bias", "v1: p95/p5 of a 15 mm Gaussian-smoothed WM field", "NOT validated (MRIQC rho 0.35, wrong sign vs score): mixes real WM variation; superseded", "Esteban2017", "drop_invalid")
add("inu_poly_range", "bias", "p95/p5 of a quadratic Legendre field fitted to log WM intensity (world coordinates)", "Low-order receive/transmit bias, separated from tissue texture", "Tustison2010")
add("inu_poly_cov", "bias", "CoV of the fitted field", "Same, as a spread", "Tustison2010")
for ax in "xyz":
    add(f"inu_{ax}_RAS", "bias", f"Linear Legendre coefficient along world {ax}", "Directional gradient of the bias (coil position, slab tilt)", "physics")
    add(f"inu_{ax}2_RAS", "bias", f"Quadratic Legendre coefficient along world {ax}", "Centre brightening (B1+ at 3 T) or slab profile", "physics")
add("inu_centre_brightening", "bias", "Median WM in the central 30 % / outer 40 % of the WM extent", "Dielectric centre brightening grows with field strength", "physics")
add("wm_resid_cov", "bias", "CoV of WM after removing the fitted field", "Residual heterogeneity: noise + tissue + high-order bias", "physics")
# ------------------------------------------------------------------ sharpness / resolution / spectrum
for c in ("fwhm_x_mm", "fwhm_y_mm", "fwhm_z_mm", "fwhm_avg_mm"):
    add(c, "sharpness", "AFNI-classic first-difference smoothness inside the brain", "Spatial autocorrelation; MRIQC agreement 0.82 (avg)", "Esteban2017")
add("fwhm_aniso", "sharpness", "max/min of fwhm_x/y/z", "Directional blur (motion along PE, slab, interpolation)", "physics")
add("edge_sigma_wmgm_mm", "sharpness", "Edge-spread sigma at the WM/GM interface: step / (sqrt(2 pi) * median gradient)", "Effective blur where the boundary is placed (error-function width at tissue boundaries)", "Bazin2020")
for a in range(3):
    add(f"edge_sigma_wmgm_ax{a}_mm", "sharpness", f"edge_sigma at interface voxels whose normal is within 25 deg of axis {a}", "Per-axis resolution", "physics")
add("edge_sigma_aniso", "sharpness", "max/min of per-axis edge sigma", "Anisotropic blur", "physics")
add("edge_sigma_head_mm", "sharpness", "Edge-spread sigma at the scalp/air edge", "Blur on a high-contrast edge independent of brain tissue (edge-spread function)", "Delakis2009")
add("lap_var_rel", "sharpness", "Variance of the Laplacian in the eroded brain / mu_wm^2", "High-frequency content: sharpness and noise together", "physics")
add("hf_power_frac", "spectrum", "3D power above half Nyquist / total (Hann window, whole FOV)", "Resolution + noise", "physics")
add("spec_slope", "spectrum", "Slope of log radial power vs log k (0.1-0.4 Nyquist)", "Anatomy-dominated spectral decay; blur steepens it", "physics")
add("spec_knee_frac", "spectrum", "k where radial power reaches 2x the noise floor", "Effective resolution limit", "physics")
for a in range(3):
    add(f"hf_frac_ax{a}", "spectrum", f"1D marginal power above half Nyquist along axis {a}", "Per-axis resolution", "physics")
    add(f"spec_cliff_ax{a}", "spectrum", f"median power at 0.9-1.0 / 0.6-0.8 Nyquist along axis {a}", "Zero filling or apodisation leaves a cliff before Nyquist", "Bernstein2001")
for ab in ("01", "02", "12"):
    add(f"kcorner_ratio_ax{ab}", "spectrum", f"Mean power in k-space corners / inscribed ring in the axis-{ab} plane", "Elliptical scanning or radial cut-offs empty the corners", "Bernstein2001")
# ------------------------------------------------------------------ artefacts
add("efc", "artefact", "Entropy focus criterion (MRIQC normalisation)", "Ghosting and blurring; MRIQC agreement 0.71", "Atkinson1997")
add("fber", "artefact", "median(fg^2)/median(bg^2)", "Energy leaked outside the head; MRIQC agreement 0.93", "Esteban2017")
add("qi1_like", "artefact", "Fraction of air above 3 sigma_mad after binary opening", "Artefactual background (QI1)", "Mortamet2009")
for a in range(3):
    add(f"ghost_band_ax{a}", "artefact", f"Mean air intensity in the head's projection band along axis {a} / sigma_mad", "Motion ghosts are copies of the head along PE", "Wood1985")
    add(f"ghost_band_ax{a}_over_off", "artefact", f"Same band / air outside all bands", "Ghost energy relative to clean air", "physics")
add("ghost_band_aniso", "artefact", "max/min of the three band means", "Ghosting is directional (PE axes), noise is not", "physics")
add("near_air_excess", "artefact", "Mean air 0-5 mm outside the head / air > 20 mm away", "Blur tails, ringing, ghosts near the head", "physics")
add("vent_edge_undershoot", "artefact", "(ventricle core - ventricle edge next to WM) / (WM - core)", "Gibbs undershoot gives > 0; blur and partial volume give < 0", "Kellner2016")
add("bg_spectral_peak", "artefact", "max / median power of the background-only spectrum (k > 0.1)", "RF spikes, stripes, periodic ghosts", "physics")
add("wrap_suspect", "artefact", "1 if the head touches both ends of one array axis", "Aliasing (wrap-around)", "physics")
# ------------------------------------------------------------------ FOV, pose, defacing, head
for c, d, r in (
    ("head_extent_x_mm", "Head-mask extent along world x", "Head size and FOV coverage"),
    ("head_extent_y_mm", "Head-mask extent along world y", "As above"),
    ("head_extent_z_mm", "Head-mask extent along world z", "Coverage in z mixes FOV and anatomy"),
    ("neck_coverage_mm", "Lowest brain label minus lowest head voxel (world z)", "How much below the brain is imaged; FOV placement"),
    ("crown_margin_mm", "FOV top minus head top (world z)", "Top-of-head cropping (0 = cut)"),
    ("head_border_contact", "Max fraction of a FOV face covered by head mask", "Cropping / wrap risk"),
    ("head_volume_ml", "Head-mask volume (incl. neck in FOV)", "Head size, coil loading; depends on FOV"),
    ("head_fov_fraction", "Head voxels / FOV voxels", "Air amount: drives MRIQC-type background metrics"),
):
    add(c, "fov_head", d, r, "physics")
add("face_zero_frac", "defacing", "Exact zeros in a box in front of the lower brain", "Defacing (zeroed face) vs vendor-masked air; defacing raises analysis failure rate", "deSitter2020")
add("face_tissue_frac", "defacing", "Head-mask fraction in the same box", "Face tissue present", "physics")
add("back_zero_frac", "defacing", "Exact zeros in a box behind the lower brain", "Reference for face_zero_frac", "physics")
add("back_tissue_frac", "defacing", "Head-mask fraction behind the lower brain", "Reference", "physics")
add("deface_index", "defacing", "back_tissue_frac - face_tissue_frac", "Positive when the face was removed", "Schwarz2021")
add("pose_yaw_deg", "pose", "Yaw of the right-left hemisphere axis (world)", "Head rotation in the scanner; tilts boundaries against the voxel grid", "physics")
add("pose_roll_deg", "pose", "Roll of the right-left axis", "As above", "physics")
add("pose_pitch_deg", "pose", "Pitch of the occipital-frontal axis", "Head flexion; changes slab coverage and PV orientation; head tilt lowered reliability", "Hedges2022")
for ax in "xyz":
    add(f"brain_centroid_{ax}_mm", "pose", f"Brain centroid world {ax} (scanner coordinates)", "Position relative to the gradient isocentre; z offset sets gradient-nonlinearity exposure", "Caramanos2010" if ax == "z" else "physics")
add("brain_centroid_dist_mm", "pose", "Distance of the brain centroid from the world origin", "Gradient non-linearity grows with distance from isocentre (valid only when the file keeps scanner coordinates)", "Jovicich2006")
# ------------------------------------------------------------------ quantization / file
add("native_dtype", "file", "Native data type", "Bit depth", "design", "keep_meta")
add("native_max", "file", "Max native value", "Scaling of the stored image", "design")
add("n_unique_head", "file", "Unique intensity values in the head", "Effective bit depth; rescaled low-bit data", "physics")
add("is_integer_valued", "file", "1 if intensities are integers", "Stored scaling history", "physics")
add("hist_comb_frac", "file", "Fraction of empty histogram bins between p1 and p99", "Comb histogram = integer data rescaled (quantisation)", "physics")
add("hdr_scl_slope", "file", "NIfTI scl_slope", "Header scaling", "design", "drop_coverage")
add("n_air", "file", "Air voxels", "Size of the background sample", "design", "redundant")
# ------------------------------------------------------------------ segmentation-derived
add("asym_<s>", "segmentation", "(L - R) / mean of L and R voxel volume (label grid)", "Implausible asymmetry flags a failed or biased segmentation", "Gibicar2021")
add("pvf_<s>", "segmentation", "Boundary voxels / structure voxels (label grid)", "Partial-volume share: first-order sensitivity of volume to boundary placement", "Lifton2015")
add("sv_<s>", "segmentation", "Voxel-face surface / volume (mm^-1)", "Thinness of the structure", "physics")
add("frag_<s>", "segmentation", "Extra connected components (sum over hemispheres)", "Label topology defects", "physics")
add("smallcomp_<s>", "segmentation", "Volume fraction outside the largest component (mean over hemispheres)", "Size of the fragments", "physics")
for c, d in (("pvf_cortex", "Boundary share of cortex"), ("sv_cortex", "Surface/volume of cortex"),
             ("pvf_wm", "Boundary share of cerebral WM"), ("sv_wm", "Surface/volume of cerebral WM")):
    add(c, "segmentation", d, "Cortex/WM boundary complexity; partial-volume sensitivity", "physics")
add("euler_wm_lh", "segmentation", "Euler characteristic of left cerebral WM label (26-connectivity)", "Topological defects (holes, handles); analogue of the FreeSurfer surface Euler number", "Rosen2018")
add("euler_wm_rh", "segmentation", "Same, right", "As above", "Rosen2018")
add("wm_hypo_frac", "segmentation", "WM-hypointensity label / cerebral WM", "Lesion load relabels WM; WMH load causes GM label errors in deep nuclei", "Dadar2021")
add("pv_gap_<t>", "segmentation", "FastSurfer partial-volume volume / voxel-count volume - 1 (table)", "How much of the volume sits in mixed voxels; scanner-dependent (explore 3)", "physics")
add("seg_sd_<t>", "segmentation", "SD of log volume across >= 4 segmenters for this scan (table; SIMON only now)", "Method disagreement per image", "design")
add("n_segmenters", "segmentation", "Number of tools with a volume for this scan", "Coverage of seg_sd", "design", "keep_meta")
# ------------------------------------------------------------------ head size / atrophy
add("icv_hull_ml", "head_atrophy", "Volume of the closed, hole-filled label hull", "Intracranial-volume proxy from labels (head-size normalisation)", "Buckner2004")
add("bpf_hull", "head_atrophy", "Tissue labels / hull", "Brain parenchymal fraction (atrophy); BPF also varies with time of day", "Nakamura2015")
add("sulcal_csf_frac", "head_atrophy", "Unlabelled voxels inside the hull / hull", "Sulcal widening (atrophy) and extracerebral CSF", "physics")
add("vent_brain_ratio", "head_atrophy", "Lateral ventricles / tissue", "Ventricular enlargement", "physics")
add("ilv_hippo_ratio", "head_atrophy", "Inferior lateral ventricle / hippocampus", "Medial-temporal atrophy proxy", "physics")
add("third_vent_ml", "head_atrophy", "Third ventricle volume", "Central atrophy", "physics")
add("cortex_wm_ratio", "head_atrophy", "Cortex / cerebral WM voxels", "Tissue balance; also contrast dependent", "physics")
add("brain_head_ratio", "head_atrophy", "Tissue volume / head-mask volume", "Head size beyond the brain (FOV dependent)", "physics")
add("skull_cap_scale", "metrology", "Scale of the skull-cap registration to the subject reference (table)", "Gradient calibration / voxel-size error; volume scales with its cube", "Clarkson2009")
add("skull_cap_scale_volume_pct", "metrology", "Same as volume percent", "Direct prediction of the volume offset", "Clarkson2009")
add("skull_unstable", "metrology", "Skull scale unstable across seeds", "Validity flag", "design", "keep_meta")
add("skull_visibly_broken", "metrology", "Skull mask visibly broken", "Validity flag", "design", "keep_meta")
add("registration_metric", "metrology", "Final registration cost", "Registration quality", "design")
# ------------------------------------------------------------------ design / test-retest
add("condition", "design", "Dataset condition (motion, PMC, average, ...)", "Experimental factor", "design", "keep_meta")
add("motion_condition", "design", "MR-ART motion instruction", "Experimental factor", "Narai2022", "keep_meta")
add("motion_score", "design", "MR-ART radiologist score 1-3", "Reference motion rating", "Narai2022")
add("block_id", "design", "dataset|subject|scanner|session", "Test-retest block", "design", "keep_meta")
add("block_size", "design", "Scans in the block", "Repeat count", "design", "keep_meta")
add("scans_per_subject", "design", "Scans of this subject in the dataset", "Design density", "design", "keep_meta")
add("order_in_block", "design", "Rank of acquisition time within the block", "Fatigue / drift within a session", "physics")
add("order_in_subject_day", "design", "Rank of acquisition time within the subject's scans", "As above across a day", "Trefler2016")
add("time_of_day_h", "design", "Acquisition clock time (h)", "Diurnal brain-volume change (hydration)", "Nakamura2015")
add("sc_time_of_day_h", "design", "Same, from the image script", "Duplicate of time_of_day_h", "design", "redundant")
add("days_since_first_scan", "design", "Days since the subject's first scan (SIMON)", "Ageing over 17 years confounds scanner in SIMON", "design")
add("acq_year", "design", "Acquisition year (SIMON only)", "Era", "design")
add("intro_year", "novelty", "First market introduction year of the scanner model (verified sources only)", "Hardware generation", "verified table")
add("scanner_age_at_scan_y", "novelty", "acq_year - intro_year (lower bound of unit age; SIMON only)", "Scanner novelty at acquisition", "design")
for c in ("flag_not_volumetric_t1", "flag_zero_core_structure", "flag_segmentation_failure"):
    add(c, "validity", c.replace("_", " "), "Exclusion flag", "design", "keep_meta")

# ------------------------------------------------------------------ literature additions (explore 5 candidates)
# Added to image_features_v2.py / scan_features_table.py in explore 6 after Kate's OK (K239, 2026-12-11 09:42Z).
# Parameters are frozen in the extractor (constants N4_SPLINE_MM, N4_SHRINK, LOCAL_SNR_THR, UNRING_SLICES).
add("aes_brain", "lit_additions", "Average edge strength: mean Sobel gradient at Canny edges (sigma 1) inside the brain mask dilated by 2 voxels, after p1-p99 normalisation in the brain mask, mean over axial slices", "Best-agreeing reference-free motion metric with radiologists; normalisation choice changes the agreement", "Marchetto2025")
add("low_snr_frac", "lit_additions", "Fraction of brain voxels whose 3x3x3 local mean / sigma_mad < 2", "Below SNR 2 magnitude data are biased by Rician noise", "Gudbjartsson1995")
add("sigma_wavelet_obj", "lit_additions", "Object-based noise sigma: median |HHH| of a one-level 3D Haar transform inside the eroded head mask / 0.6745 (no Rician correction)", "Object-based wavelet-MAD noise estimator is robust to background artefacts such as ghosting", "Coupe2010")
add("snr_bg_vs_object", "lit_additions", "sigma_wavelet_obj / sigma_mad (object vs background noise estimate)", "Object-based (wavelet-MAD) Rician noise estimator is robust to background artefacts such as ghosting. That background-vs-object disagreement flags filtered or non-stationary noise is our inference.", "Coupe2010")
add("gibbs_unring_energy", "lit_additions", "Sum of squared change from subvoxel-shift unringing (dipy, 9 central axial slices) inside the brain / demeaned brain energy", "Direct ringing amplitude", "Kellner2016")
add("n4_log_bias_range", "lit_additions", "p99 - p1 of the N4 log bias field in the brain mask (SimpleITK, 4x shrink, B-spline distance 100 mm, 4 x 50 iterations)", "Bias estimate depends on spline distance; fixed parameter needed (50-100 mm best at 3T)", "Boyes2008")
add("n4_log_bias_sd", "lit_additions", "SD of the N4 log bias field in the brain mask (same fit as n4_log_bias_range)", "Same as n4_log_bias_range, less sensitive to the mask edge", "Boyes2008")
add("is_mp2rage", "lit_additions", "1 if the sidecar series/protocol/sequence/image type names an MP2RAGE or UNI image", "At 7T, residual B1+ (transmit) inhomogeneity in MP2RAGE biases cortical thickness; that MP2RAGE removes receive bias is not in this abstract (Marques2010)", "Haast2018")
add("icv_seg_sd", "lit_additions", "SD of log intracranial volume (eTIV / tiv_seg) across tools that report one, >= 3 tools (SIMON only)", "ICV error is tool specific and depends on skull size, sex and atrophy", "Nordenskjold2013")
add("synthseg_qc", "lit_additions", "SynthSeg+ automated QC score", "Built-in segmentation quality estimate", "Billot2023PNAS", "candidate")
add("sc_device_id", "lit_additions", "One-way 12-hex token of vendor + sidecar DeviceSerialNumber (raw serial never stored)", "Same-model scanners still differ and drift: a random effect for the physical unit", "Takao2011")
add("t1w_t2w_ratio_gm", "lit_additions", "Median cortical T1w/T2w, same-subject T2w resampled through scanner coordinates without registration (ds004332 only)", "Regional GWC decline tracks myelination", "VidalPineiro2016")
add("t1w_t2w_gm_over_wm", "lit_additions", "t1w_t2w_ratio_gm / median cerebral-WM T1w/T2w (scale-free)", "Removes the arbitrary T1w and T2w intensity scales of uncalibrated ratios", "physics")
add("brain_age_gap", "lit_additions", "Predicted brain age minus age", "Downstream motion-sensitivity readout on MR-ART", "Moqadam2024", "candidate")
add("defaced_method", "lit_additions", "Defacing method per dataset from its documentation (defacing_v1/defacing_methods.tsv; 'not stated' kept)", "Defacing raises analysis failure rate", "deSitter2020", "keep_meta")


# ------------------------------------------------------------------ semantic-check corrections (explore 6)
# From bib_verify_explore5/semantic_check.tsv (2026-12-11): 7 NOT SUPPORTED claims re-pointed, 59 WEAKER claims
# reworded to what the verified abstract states. feature -> (rationale, source key).
CORRECTIONS = {'age': ('GM/WM contrast varies with age and affects thickness estimates; adjusting for contrast raised age '
         'sensitivity. Boundary shift is our inference.',
         'Westlye2009'),
 'ambig_<s>': ('Surface determination (edge-position estimate) carries an uncertainty that propagates to fitted '
               'dimensions (x-ray CT, ramp-edge Monte Carlo). Partial-volume and threshold-flip framing is our '
               'analogue.',
               'Lifton2015'),
 'anisotropy': ('Anisotropic vs isotropic voxels produced significant measurement bias in cortical and some '
                'subcortical measures; partial-volume mechanism is physics.',
                'Wonderlick2009'),
 'bg_L_eff': ('Background-noise statistics of phased-array magnitude images depend on the number of receivers (noise '
              'variance = background mean square / 2N); receiver correlation shifts SNR by up to 20%. '
              '"Coil-combination fingerprint" is our interpretation.',
              'Constantinides1997'),
 'bg_ks_rayleigh': ('Air-background analysis of magnitude images detects degradation (motion, ghosting, blurring, '
                    'residual magnetisation). The QI2 noise-fit definition is not in the abstract.',
                    'Mortamet2009'),
 'bg_kurt': ('Background kurtosis as an MRIQC IQM; "ghosts, spikes, structured background" is not stated in this '
             'abstract.',
             'Esteban2017'),
 'bg_moment_ratio': ('Under GRAPPA the Rician model fails; magnitude noise follows a noncentral Chi with an '
                     'effective (reduced) coil number. The pi/4 ratio and its direction of change are physics, not '
                     'from this abstract.',
                     'AjaFernandez2011'),
 'bg_sigma_octant_cov': ('Spatially non-stationary noise under parallel reconstruction and intensity correction.',
                         'AjaFernandez2015'),
 'brain_centroid_dist_mm': ('Gradient-distortion effects on volume grow with Z-distance from isocentre (valid only '
                            'when the file keeps scanner coordinates)',
                            'Caramanos2010'),
 'brain_p01_rel_wm': ('Histogram-based intensity standardisation: learned parameters map each image histogram to a '
                      'standard histogram. Percentile landmarks are not named in the abstract.',
                      'NyulUdupa1999'),
 'brain_p05_rel_wm': ('Histogram-based intensity standardisation: learned parameters map each image histogram to a '
                      'standard histogram. Percentile landmarks are not named in the abstract.',
                      'NyulUdupa1999'),
 'brain_p25_rel_wm': ('Histogram-based intensity standardisation: learned parameters map each image histogram to a '
                      'standard histogram. Percentile landmarks are not named in the abstract.',
                      'NyulUdupa1999'),
 'brain_p50_rel_wm': ('Histogram-based intensity standardisation: learned parameters map each image histogram to a '
                      'standard histogram. Percentile landmarks are not named in the abstract.',
                      'NyulUdupa1999'),
 'brain_p75_rel_wm': ('Histogram-based intensity standardisation: learned parameters map each image histogram to a '
                      'standard histogram. Percentile landmarks are not named in the abstract.',
                      'NyulUdupa1999'),
 'brain_p95_rel_wm': ('Histogram-based intensity standardisation: learned parameters map each image histogram to a '
                      'standard histogram. Percentile landmarks are not named in the abstract.',
                      'NyulUdupa1999'),
 'brain_p99_rel_wm': ('Histogram-based intensity standardisation: learned parameters map each image histogram to a '
                      'standard histogram. Percentile landmarks are not named in the abstract.',
                      'NyulUdupa1999'),
 'cjv': ('CJV of WM and GM (overlap of the two intensity distributions), the most accurate indirect INU-correction '
         "metric when noise is controlled. MRIQC agreement 0.67 is this project's measurement.",
         'Ganzetti2016'),
 'cnr': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 only for "
         'the IQM as implemented in MRIQC.',
         'Esteban2017'),
 'deface_index': ('De-facing (face removal) alters automated brain measurements; face replacement reduces this. The '
                  'index sign is our definition.',
                  'Schwarz2021'),
 'edge_sigma_head_mm': ('Limiting resolution can be measured by fitting an edge-spread-function model at material '
                        'interfaces (shown on phantoms); applying it to the head-air edge in vivo is our analogue.',
                        'Delakis2009'),
 'efc': ("Entropy focus criterion responds to motion ghosting and blurring. (MRIQC agreement 0.71 is this project's "
         'measurement, not from the paper.)',
         'Atkinson1997'),
 'face_zero_frac': ('Facial feature removal degrades automated analysis (more failures); the contrast with '
                    'vendor-masked air is not studied.',
                    'deSitter2020'),
 'fber': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 only for "
          'the IQM as implemented in MRIQC.',
          'Esteban2017'),
 'field_T': ('Field strength (1.5 vs 3 T) introduces a bias in automated volumes. SNR/T1/B1 scaling with field is '
             'physics.',
             'Jovicich2009'),
 'fwhm_avg_mm': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 "
                 'only for the IQM as implemented in MRIQC.',
                 'Esteban2017'),
 'fwhm_x_mm': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 "
               'only for the IQM as implemented in MRIQC.',
               'Esteban2017'),
 'fwhm_y_mm': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 "
               'only for the IQM as implemented in MRIQC.',
               'Esteban2017'),
 'fwhm_z_mm': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 "
               'only for the IQM as implemented in MRIQC.',
               'Esteban2017'),
 'gwc_frontal': ('Regional GM/WM contrast decline tracks intracortical myelin; the receive-profile part is physics',
                 'VidalPineiro2016'),
 'gwc_occipital': ('Regional GM/WM contrast decline tracks intracortical myelin; the receive-profile part is physics',
                   'VidalPineiro2016'),
 'gwc_parietal': ('Regional GM/WM contrast decline tracks intracortical myelin; the receive-profile part is physics',
                  'VidalPineiro2016'),
 'gwc_temporal': ('Regional GM/WM contrast decline tracks intracortical myelin; the receive-profile part is physics',
                  'VidalPineiro2016'),
 'icv_hull_ml': ('Head-size normalisation by an automated ICV proxy (atlas scaling factor validated against manual '
                 "TIV, r=0.93). A label-hull proxy is not this paper's method.",
                 'Buckner2004'),
 'inu_poly_cov': ('Smooth bias field estimated by B-spline fitting (N4); low-order polynomial form and '
                  'receive/transmit attribution are not stated.',
                  'Tustison2010'),
 'inu_poly_range': ('Smooth bias field estimated by B-spline fitting (N4); low-order polynomial form and '
                    'receive/transmit attribution are not stated.',
                    'Tustison2010'),
 'inu_range': ("INU range as an MRIQC-style IQM; the validation statement is this project's own result.",
               'Esteban2017'),
 'is_mp2rage': ('At 7T, residual B1+ (transmit) inhomogeneity in MP2RAGE biases cortical thickness; that MP2RAGE '
                'removes receive bias is not in this abstract (Marques2010).',
                'Haast2018'),
 'kcorner_ratio_ax01': ('Data in k-space corners (outside the inscribed ellipse) add resolution only with '
                        'zero-filled reconstruction; radial windowing removes them. That elliptical scanning empties '
                        'the corners is physics, not this abstract.',
                        'Bernstein2001'),
 'kcorner_ratio_ax02': ('Data in k-space corners (outside the inscribed ellipse) add resolution only with '
                        'zero-filled reconstruction; radial windowing removes them. That elliptical scanning empties '
                        'the corners is physics, not this abstract.',
                        'Bernstein2001'),
 'kcorner_ratio_ax12': ('Data in k-space corners (outside the inscribed ellipse) add resolution only with '
                        'zero-filled reconstruction; radial windowing removes them. That elliptical scanning empties '
                        'the corners is physics, not this abstract.',
                        'Bernstein2001'),
 'model_norm': ('Platform (vendor/model) differences bias volumes; major upgrades within a platform had minimal '
                'effect.',
                'Jovicich2009'),
 'pose_pitch_deg': ('Head tilt had the largest adverse effect on test-retest reliability (e.g. right thickness ICC '
                    '0.74). Slab coverage and partial-volume orientation are not stated.',
                    'Hedges2022'),
 'pvf_<s>': ('Surface determination (edge-position estimate) carries an uncertainty that propagates to fitted '
             'dimensions (x-ray CT, ramp-edge Monte Carlo). Partial-volume and threshold-flip framing is our '
             'analogue.',
             'Lifton2015'),
 'sc_imgtype_ND': ('Gradient non-linearity correction improves multi-site image reproducibility; volume rescaling '
                   'away from isocentre: Caramanos2010 or Thaler2023.',
                   'Jovicich2006'),
 'sc_imgtype_NORM': ('Prescan Normalize changes MRIQC image quality and regional signal; effect on segmenter bias '
                     'field is not stated.',
                     'Schmitt2021'),
 'sc_pct_sampling': ('Whether k-space corners are used (zero-filling vs radial windowing) makes resolution angle '
                     'dependent; the claim about elliptical scanning dropping corners is physics.',
                     'Bernstein2001'),
 'scanner_software': ('Reconstruction and filtering may change between releases (physics reasoning; Jovicich2009 '
                      'found major upgrades had minimal effect)',
                      'physics'),
 'sd_air': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 only "
            'for the IQM as implemented in MRIQC.',
            'Esteban2017'),
 'sigma_immerkaer_air': ('Fast estimator of additive zero-mean Gaussian noise variance; magnitude background is '
                         'Rayleigh, so a bias is expected (physics).',
                         'Immerkaer1996'),
 'sigma_immerkaer_wm': ('Local noise variance estimate in a homogeneous region; texture inflates it. Working with '
                        'zero-filled background is our inference.',
                        'Immerkaer1996'),
 'sigma_mad': ('Noise can be estimated from the magnitude image (Rician model). The MAD estimator is not from this '
               'paper; Coupe2010 for a robust MAD estimator.',
               'Gudbjartsson1995'),
 'sigma_ratio_mean_median': ('Background-based SNR (mean or SD of background) disagrees with true SNR under '
                             'multichannel coils, parallel imaging and reconstruction filters. The ratio values are '
                             'physics; note mean/median of a pure Rayleigh is about 1.06, not 1.',
                             'Dietrich2007'),
 'skull_cap_scale': ('Scanner voxel-size (scaling) changes confound serial volume measures and can be corrected with '
                     'a phantom or 9-DOF registration. The cube law is physics; skull-surface scaling is closer to '
                     'Takao2011 (SIENA skull-based geometry correction).',
                     'Clarkson2009'),
 'skull_cap_scale_volume_pct': ('Residual linear voxel scalings caused a mean absolute volume change of 0.20% (SD '
                                '0.20) in ADNI 1-year pairs.',
                                'Clarkson2009'),
 'snr_bg_vs_object': ('Object-based (wavelet-MAD) Rician noise estimator is robust to background artefacts such as '
                      'ghosting. That background-vs-object disagreement flags filtered or non-stationary noise is '
                      'our inference.',
                      'Coupe2010'),
 'snr_gm': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 only "
            'for the IQM as implemented in MRIQC.',
            'Esteban2017'),
 'snr_wm': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 only "
            'for the IQM as implemented in MRIQC.',
            'Esteban2017'),
 'snrd_wm': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 only "
             'for the IQM as implemented in MRIQC.',
             'Esteban2017'),
 'spec_cliff_ax0': ('Zero filling and windowing change the effective spatial resolution; the spectral "cliff before '
                    'Nyquist" is physics, not stated in the abstract.',
                    'Bernstein2001'),
 'spec_cliff_ax1': ('Zero filling and windowing change the effective spatial resolution; the spectral "cliff before '
                    'Nyquist" is physics, not stated in the abstract.',
                    'Bernstein2001'),
 'spec_cliff_ax2': ('Zero filling and windowing change the effective spatial resolution; the spectral "cliff before '
                    'Nyquist" is physics, not stated in the abstract.',
                    'Bernstein2001'),
 'time_of_day_h': ('Brain volume (BPF) is larger in the morning; the hydration mechanism is not stated in this '
                   'abstract.',
                   'Nakamura2015'),
 'vendor_norm': ('Vendor (Siemens vs GE) introduces a volume bias; the mechanisms listed are not stated.',
                 'Jovicich2009'),
 'vent_edge_undershoot': ('Gibbs ringing produces oscillations (over- and undershoot) next to sharp tissue '
                          'boundaries; the sign convention vs blur/partial volume is physics.',
                          'Kellner2016'),
 'voxel_vol_mm3': ('Anisotropic vs isotropic voxels bias cortical and some subcortical measures; partial-volume size '
                   'per boundary is physics',
                   'Wonderlick2009'),
 'wm2max': ("IQM as implemented in MRIQC. Agreement value is this project's own measurement; cite Esteban2017 only "
            'for the IQM as implemented in MRIQC.',
            'Esteban2017')}
_hit = set()
for _e in S:
    if _e["pattern"] in CORRECTIONS:
        _e["rationale"], _e["source"] = CORRECTIONS[_e["pattern"]]
        _hit.add(_e["pattern"])
assert _hit == set(CORRECTIONS), sorted(set(CORRECTIONS) - _hit)
