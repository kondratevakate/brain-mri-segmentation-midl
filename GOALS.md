# Goals: MIDL 2027 error-budget paper ("How much of a brain volume change is the scanner?")

Goal register (brain AGENTS-044). Kate decides goals; agents propose (status `proposed`). Briefs and status
reports cite these IDs instead of retelling them. Kate narrows or drops a goal; the row is then edited and her new
quote added with its date. Rows are never deleted. "Done" for the paper only when no row is open. Only the
orchestrator (Owner of the rows) edits this file; other sessions send it proposed changes.
Draft of 2026-12-09 from Kate's messages (conversation index) and docs/HANDOFF_extension.md as of
2026-12-09T05:45Z; statuses after that time are not reflected. Checked by
C:/Projects/00_infra/brain/checks/test_goal_registers.py.
Kate's quotes are English translations (this repo is public; no Cyrillic in it); context added in [brackets]
where a literal translation loses meaning. The Russian originals for the quote check are in the private
brain tree, `checks/goal_quotes/brain-mri-segmentation-midl.tsv`.

dataset_tables: tab:datasets

| ID | Goal | Status | Owner | Kate |
|---|---|---|---|---|
| G1 | Confirm or refute the error budget on several open datasets. Done when: every RQ row below has a number per dataset it names, or a reason Kate accepted. | open | local_3eafcf93 | «this budget has to be confirmed or refuted on other datasets» 2026-12-04 |
| G2 | Figure 1: every dataset as a row, bars coloured by the parts of the error, brain heatmap beside it. Done when: Fig 1 has rows SIMON, MyConnectome, ON-Harmony, SRPBS, MR-ART, ds004332, M4Raw, Maclaren, THP; a row without numbers is drawn as "pending", never removed (commit 92a3710 removed Maclaren and THP; to be reverted). | open | local_3eafcf93 | «I want every dataset there as a row, with each dataset's bar coloured by the parts the error is built from» 2026-12-07 |
| G3 | Redraw the figures that left gaps on held-out datasets. Done when: THP and Maclaren cells are filled in Fig 1 and Fig 3 (b), after G5 and G14. | open | local_3eafcf93 | «redraw the figures where we left gaps for the held-out datasets» 2026-12-09 |
| G4 | RQ1 repeat: precision of a change within one person, by category (hippocampus, cortex, deep structures, CSF, bone, vessels). Done when: same-scanner SD per category on SIMON, MyConnectome, ON-Harmony, M4Raw and Maclaren. Partial: `DATA/budget_covariance_v1_20261207/onharmony_variance_components.tsv` | open | local_3eafcf93 | «RQ1. Precision of a change within one person» 2026-12-06; «bone is definitely needed here too, and vessels» 2026-12-06 |
| G5 | Segment Maclaren ds000239 (120 T1w, FastSurfer on GCP) and put it into RQ1 and Figure 1. Done when: volumes CSV with sha256, QC sheet accepted by Kate, Maclaren row in Fig 1 and in tab:datasets of midl27.tex. | open | local_3eafcf93 | «Yes, download it» 2026-12-06; «just use GCP already» 2026-12-07 |
| G6 | RQ2 device and protocol: systematic shift of one scan from scanner and protocol, on ON-Harmony and SRPBS. Done when: scanner SD per structure; SRPBS 2.23 vs 2.78 % explained, or both reported with Kate's choice. Partial: `DATA/budget_covariance_v1_20261207/`. Explained 2026-12-09 [measured, awaiting Kate's OK to close]: 2.23 % is SD of site means of 100 ln offsets on 95 scans (Table 2); 2.78 % is SD of percent offsets on 99 scans (budget_covariance_v1, raw table with the 4 shared-image scans the appendix removes). Scan set ~0.55 points, log vs percent 0.02-0.06; the paper value is 2.23 %. Source: changes_v11.md, commit f6bf32f. | open | local_3eafcf93 | «RQ2. Systematic shift of a single scan» 2026-12-06 |
| G7 | ON-Harmony Siemens clip-at-0 rerun compared with the raw run. Done when: clip0 vs raw table over all 75 scans. | open | local_3eafcf93 | «Yes, starting with a smoke test» 2026-12-06 |
| G8 | Skull registration check on SIMON: ANTs against SimpleITK. Done when: SD of the offset for hippocampus and cortex, per-scan difference, QC of the largest gaps. | open | local_3eafcf93 | «Yes, run ANTs» 2026-12-08 |
| G9 | RQ2d field strength 1.5 T vs 3 T (ADNI was the candidate). Done when: Kate confirms the move to future work recorded as "decision 9" in prereg note 7.2; her own words for that move were not found in the conversation index. | open | local_3eafcf93 | «RQ2. Systematic shift of a single scan» 2026-12-06 |
| G10 | RQ2e modality (CT + MRI), narrowed by Kate to a statement in Limitations. Done when: the Limitations section says it. | open | local_3eafcf93 | «CT + MRI can go into Limitations» 2026-12-07 |
| G11 | RQ3 motion on MR-ART, both variants computed before the choice. Done: SD per structure, all scans and flagged variants, `C:/Projects/data/datasets/neuroimaging/mr-art-ds004173/1.0.2/derived/fastsurfer-2.5.3-segonly-gpu-t4-v1/summary_v4_flags14_20261208/` | done | local_3eafcf93 | «You can compute everything first and then decide» 2026-11-29 |
| G12 | RQ3 motion on ds004332 (nod and shake, PMC on and off). Done when: Kate's QC verdict on the failure sheets; wore vs wre split; RQ3 text in the draft. Partial: `DATA/ds004332-fastsurfer-gpu-t4-v1-20261208/gpu_l4_full/volumes_ds004332.csv` | open | local_3eafcf93 | «show the QC sheet of the failures without PMC [prospective motion correction], and check by eye yourself that everything is fine» 2026-12-08 |
| G13 | RQ4 image or segmenter on SIMON, with test-time augmentation instead of one line per segmenter. Done when: augmentation set fixed in writing, TTA run on the chosen segmenters, Kate's QC verdict. | open | local_3eafcf93 | «instead of one line per segmentor, can we do test-time augmentation after all?» 2026-12-08 |
| G14 | RQ5 closing test on the held-out Traveling Human Phantom (THP) with a 95 % interval. Done when: fit with seed 20261209, primary and no-L4 verdicts in `DATA/thp_rq5_fit_v1_20261209/`. | open | local_3eafcf93 | «THP + 95% interval» 2026-12-06; «yes, launch it» 2026-12-09 |
| G15 | Figure 3: by eye, which errors move together, which can be predicted, and where the next lever is. Done when: panel (c) relabel decided by Kate; caption matches. Draft: `DATA/budget_fig3_v2_20261208/figure3_v2.png` | open | local_3eafcf93 | «I want one to be able to conclude here by eye which errors go together, which can be predicted and which cannot» 2026-12-08 |
