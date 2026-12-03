# 10 Maskface with pooled parameters

This stage applies the twelve configurations frozen for the fsaverage pooled
experiment to all 61 EEG runs. It verifies the selection against the
fsaverage reconstruction manifest and uses the existing Maskface BEM,
source space, and shared HydroCel-256 forward. The reconstruction uses
no individual digitization. All seven subjects contributed to parameter
selection, so these are in-sample results.

From the repository root:

```bash
export MNE_DONTWRITE_HOME=true
export MPLCONFIGDIR=/tmp/maskface-matplotlib

script=localize_mi_average_seven/maskface_template/10_pooled_no_digitization/01_run_pooled.py
.venv/bin/python "$script" --phase reconstruct --quiet
```

The command resumes pending fits in
`localize_mi_average_seven/outputs/10_pooled_no_digitization/`.
The ledger is `01_execution_status.csv`. The per-method counts are in
`07_execution_summary.csv`. Use `--phase plan` to verify inputs and the
checkpoint without running fits.

After the pooled, LOSO, and Single Reference fits have finished, generate
the per-method and overall strategy boxplots from the repository root:

```bash
.venv/bin/python localize_mi_average_seven/maskface_template/10_pooled_no_digitization/02_plot_results.py
```

The figures and matched distance table are written to
`localize_mi_average_seven/outputs/11_compare_maskface_parameter_strategies/`.
The plots use the fsaverage comparison's unregistered HEAD diagnostic
distance and audited stimulation coordinates. Single Reference contributes
the median of its six successful fits for each matched run and method.
The distances measure coordinate separation without anatomical
registration. Pooled parameter selection is in-sample.
