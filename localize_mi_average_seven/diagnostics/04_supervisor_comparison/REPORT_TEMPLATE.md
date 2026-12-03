# Average-Seven supervisor comparison

[Figure A, sub-03 e62](figure_A_e62.png) shows a supported left-cranial example above coronal vault sections. [Figure B, sub-03 e248](figure_B_e248.png) shows a facial and low-MRI-support example above coronal face/orbit sections. Both figures use the same model order and electrode identity. Low MRI support is a diagnostic proxy.

The top row shows the unsigned distance from the electrode to the closest point on the scalp triangle mesh. Each panel uses the first residual-aligned oblique plane from the coverage report, so both endpoints are in the plane and the panel scale is fixed across models. The cyan contour is scalp, the magenta dot and arrow show the electrode and displacement from the scalp, and the green dot marks the closest scalp point. The distances quantify geometric electrode-to-scalp mismatch. Source localization error is outside this report.

The bottom row shows grayscale T1 slices with inner skull in red, outer skull in yellow, and outer skin in cyan. The sections use the same coronal offsets from the stored model-specific scanner-RAS anchors as the anatomical review protocol. These are regional context slices independently positioned in each MRI. They do not trace the residual plane or establish voxelwise anatomical correspondence.

## Input audit

| Model | Sub-03 alignment and electrode evidence | Existing anatomical review |
| --- | --- | --- |
| Pydeface Average-Seven | The saved retry-1 sub-03 transform and scalp-geometry audit provide e62 and e248. | The original overlap and coronal reviews and stage 07 vault and inferior views exist. |
| Native sub-03 | The released head-to-surface HDF5 agrees with the inverse transform in the native forward. The scalp-geometry audit provides e62 and e248. | Stage 08 vault, left lateral, face/orbit and inferior views exist for sub-03. |
| fsaverage | The saved retry-1 sub-03 transform and scalp-geometry audit provide e62 and e248. The earlier supported left-cranial figure depicted e69. Figure A renders the saved e62 endpoints. | Stage 08 vault, left lateral, face/orbit and inferior views exist. |
| Maskface Average-Seven | The fixed-montage template HEAD transform belongs to the shared forward. The participant-specific rigid sub-03 transform and independently reviewed Maskface MRI fiducials are missing. | Stage 08 vault, left lateral, face/orbit and inferior views exist. Exploratory BEM run 05 is complete and the anatomical approval decision is pending. |

The reporting script reuses the saved endpoints, surfaces, MRIs and regional anchors. It renders new combined figures and 14 [individual components](components/) using the prior plane and overlay routines. It verifies consumed MRI, mesh and residual-ledger checksums against the completed diagnostic manifests. No prior PNGs are embedded. Maskface anatomy uses the baseline watershed review surfaces. Maskface residuals are blank in both figures and in the [residual CSV](residual_distances.csv).

## Manual execution

From the repository root, choose a fresh run directory.

```bash
export MPLCONFIGDIR=/tmp/mikulan-supervisor-matplotlib
export MNE_DONTWRITE_HOME=true
report=localize_mi_average_seven/diagnostics/04_supervisor_comparison
.venv/bin/python "$report/build_report.py" --output-root "$report/run_02"
```

For a future Maskface residual panel, the existing stage 08 rigid alignment procedure requires a completed BEM run, manually reviewed LPA/nasion/RPA saved in MRI surface RAS, and a reviewer decision tied by checksum to the fiducials and BEM manifest. Follow the **Rigid alignment after BEM and fiducial review** section of the [stage 08 runbook](../../../maskface_template/08_anatomical_review_bem/README.md). Generate the sub-03 e62 and e248 endpoints from the resulting participant-specific transform before adding Maskface residuals to the report. The figure script uses the current audited three-model endpoints and does not launch alignment, change surfaces, or alter approval records.
