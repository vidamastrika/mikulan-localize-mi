# Maskface Average-Seven · sub-03 scalp review

**Alignment is pending independent landmark and scalp review.** No
participant-specific Maskface EEG transform, approved MRI fiducials, or
Maskface sub-03 ICP results were present at preparation. The fixed
HydroCel template-HEAD transform is unrelated to the participant's HEAD
frame. See the [earlier prerequisite audit](../run_02/REPORT.md).

## Anatomy evidence and decisions

The [full-resolution geometry evidence](geometry_evidence.json) uses the
baseline Maskface watershed layers. Each of the inner skull, outer skull
and scalp has 10,242 vertices and 20,480 triangles, one connected
component, zero boundary or nonmanifold edges, and Euler characteristic 2.
The inner skull is fully contained within the outer skull, and the outer
skull is fully contained within the scalp by the recorded vertex tests.
The recorded triangle screen found zero inter-layer intersections or
self-intersection pairs for those layers. The contact screen excludes
self-pairs sharing vertices. These results support geometric plausibility.

The original outer-skin spans are 155.2 mm left to right, 207.3 mm
anterior to posterior, and 235.0 mm inferior to superior. The original
MRI and surface checksums match the completed geometry review. The
overlays use the FreeSurfer surface-RAS to scanner-RAS bridge from the
T1 header and provide MRI evidence about where the contours lie. Review
the cyan scalp against visible tissue at the
[vault](anatomy_views/maskface_baseline_vault.png),
[left](anatomy_views/maskface_baseline_left_lateral.png) and
[right](anatomy_views/maskface_baseline_right_lateral.png) sides,
[face/orbits](anatomy_views/maskface_baseline_face_orbits.png) and
[inferior skull base](anatomy_views/maskface_baseline_inferior_skull_base.png).
Record uncertainty at masked, orbital, and inferior boundaries.

Two decisions have separate scopes. [scalp_review.json](scalp_review.json)
asks whether this exact MRI and scalp are suitable for an exploratory rigid
sensor fit. Three-layer forward-model approval also requires independent
assessment of inner and outer skull tissue correspondence and the existing
[Stage 08 anatomical approval procedure](../../../maskface_template/08_anatomical_review_bem/README.md).
Exploratory BEM run 05 completed numerically with anatomical approval
pending. A scalp-only fit uses the original outer skin and requires no
BEM solution, cortical sources, or forward-model approval.

## Landmark provenance and source files

The seven released BIDS sidecars repeat identical LPA, NAS and RPA
coordinates. The earlier audit could not resolve whether these entries
should be interpreted as surface RAS or forward HEAD. They provide no
independent sub-03 landmark measurement and must not be copied into
Maskface. A Talairach-derived estimate or an initial GUI marker can guide
navigation only. The pending identification file deliberately has null
coordinates.

| Step | Existing implementation or source |
| --- | --- |
| Landmark placement | Maskface FreeSurfer run 07 `subjects/average_seven_maskface/mri/T1.mgz`; original `watershed_surfaces/average_seven_maskface_outer_skin_surface`; MNE GUI MRI fiducial controls and the Stage 08 review runbook. |
| Initialization and MRI frames | `maskface_template/08_anatomical_review_bem/03_compare_rigid_alignment.py` and `scripts/execution.py::coregister` use MNE's three-fiducial MRI-to-Neuromag-HEAD transform. Invert it for the HEAD-to-MRI initialization. `diagnostics/02_scalp_geometry/diagnose.py::MRI` samples MRI through the T1 header bridge. |
| Rigid refinement | `cross_subject_fsaverage/scripts/02_coregister_eeg.py::icp`; settings in `localize_mi_average_seven/config/experiment.json`. The released native sub-03 forward and `diagnostics/01_eeg_alignment/run_01/02_recovered_sensors.csv` provide and verify the original HEAD-metre sensor locations. |
| Residuals | `diagnostics/02_scalp_geometry/geometry.py::triangle_distance` gives the exact closest point on the scalp triangles in surface RAS mm. |
| Figure A | `diagnostics/04_supervisor_comparison/build_report.py::residual_panel` and `complete_maskface_e62.py::replace_panel` reuse the original Figure A framing and replace only its top-right pixels. |

## Manual landmark and scalp review

Run from the repository root on a machine with a graphical MNE/PyVistaQt
session. The review run includes a disposable GUI subject that references
the original MRI and scalp. The GUI writes the candidate FIF into this
review subject.

```bash
export MNE_DONTWRITE_HOME=true
export MPLCONFIGDIR=/tmp/mikulan-supervisor-matplotlib
diag=localize_mi_average_seven/diagnostics/04_supervisor_comparison
review="$diag/run_03"
fid_review="$diag/run_04"
fit="$diag/run_05"
subject=average_seven_maskface

.venv/bin/python - "$review/landmark_subjects" "$subject" <<'PY'
import sys
import mne

mne.viz.set_3d_backend("pyvistaqt")
mne.gui.coregistration(subject=sys.argv[2], subjects_dir=sys.argv[1],
                        head_high_res=False, block=True)
PY
```

Identify NAS at the midline nasal root and LPA/RPA just anterior to the
left/right tragus, using the anatomy and left/right orientation. In the
GUI, unlock fiducials, select each LPA/Nasion/RPA radio button and place
each marker on the displayed scalp. Replace any estimate shown on
startup. Lock fiducials, click **Save MRI Fid.**, then close the GUI.
The export is MNE MRI surface RAS in metres. Surface RAS axes point right,
anterior and superior. Scanner-RAS and voxel coordinates use distinct
origins or units. If masking or coverage prevents confident placement,
leave the record pending.

```bash
fid="$review/landmark_subjects/$subject/bem/$subject-fiducials.fif"
.venv/bin/python "$diag/maskface_scalp_diagnostic.py" capture \
  --fiducials "$fid" --output-root "$fid_review"
```

Open `run_04/fiducial_review.png` for sagittal, coronal and axial
T1 sections centered on each picked location. Check the MRI landmark,
side, and scalp placement. An independent reviewer records their name
and rationale in `run_04/fiducial_review.json`. Set each
`review_status` and the overall `status` to `APPROVED` only after
review, with a note for each landmark. Preserve the coordinates, frame,
units and hashes. If the scalp overlays support the exploratory fit,
record the reviewer and rationale in `run_03/scalp_review.json` and set
its status to `APPROVED_FOR_SCALP_DIAGNOSTIC`. If either decision is
uncertain, stop before fitting.

## Fit and comparison

```bash
.venv/bin/python "$diag/maskface_scalp_diagnostic.py" fit \
  --review-root "$review" --fiducial-root "$fid_review" --output-root "$fit"
```

The fit uses rigid rotation and translation only, with up to 40 iterations
and 15% trimming. It saves the initialization and refined transform,
per-electrode closest triangle points, and a summary including e62 and
e248. The historical gate uses nearest **vertex** distances with median
≤10 mm and p95 ≤20 mm. The summary also reports the exact **triangle**
distances, maximum and count over 20 mm. A failed fit is retained with its
transform, metrics and whole-fit QA projections. It cannot replace Figure A.

After a numerical pass, inspect `run_05/whole_fit_review.png` and
`run_05/maskface_e62_review.png`. Have the reviewer record the visual
decision and rationale in `run_05/comparison_review.json` and set
`status` to `APPROVED_FOR_COMPARISON` only if the fit and panel support
the comparison. Then render:

```bash
.venv/bin/python "$diag/maskface_scalp_diagnostic.py" render --fit-root "$fit"
```

The individual panel and updated Figure A go into
`run_05/approved_comparison/`. The three existing residual panels and
the full BEM row retain their original pixels. No command runs EEG source
reconstruction, modifies surfaces, or rebuilds the MRI.
