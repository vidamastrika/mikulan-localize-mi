# 11 Pooled parameters with the fsaverage template

Select one configuration per method using the frozen parameter-grid results
for all seven subjects and 61 runs. The selection uses the LOSO reliability
screen and ranks eligible configurations by the mean of the seven subject
medians, then pooled median, pooled mean, and configuration key.

Reconstruction uses the existing shared fsaverage EEG forward and fixed
HydroCel-256 montage. There are 732 fits across 12 methods. The results are
in-sample because all seven subjects contributed to parameter selection.

Run from the repository root:

```bash
export MNE_DONTWRITE_HOME=true
export MPLCONFIGDIR=/tmp/fsaverage-matplotlib
script=cross_subject_fsaverage/template_montage_no_digitization/scripts/11_run_pooled.py

# Run selection once for a fresh output directory.
.venv/bin/python "$script" --phase select

# Run all pending fits. Reuse this command to resume.
.venv/bin/python "$script" --phase reconstruct --quiet
```

Use `--phase plan` to validate the checkpoint without fitting. Output lives
under `outputs/11_pooled_no_digitization/`. The top level contains selected
settings and the candidate audit. The `fsaverage/` subfolder contains
`01_execution_status.csv`, `06_frozen_run_manifest.json`, and
`07_execution_summary.csv`.
