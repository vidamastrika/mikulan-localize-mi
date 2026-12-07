# Fixed HydroCel-256 comparison

The primary comparison uses the shared fsaverage forward and shared Maskface Average-Seven forward. Both use the frozen 256-channel GSN-HydroCel layout in HEAD coordinates. Maskface uses the existing three-layer BEM and cortical source space. Participant-specific montage and anatomical registration experiments are outside this comparison.

## Reconstruction audit

| Strategy | Maskface PASS | Maskface FAIL | fsaverage PASS | fsaverage FAIL | Pending |
|---|---:|---:|---:|---:|---:|
| LOSO | 732 | 0 | 732 | 0 | 0 |
| Single Reference | 4,384 | 8 | 4,387 | 5 | 0 |
| All-Seven pooled (in-sample) | 732 | 0 | 732 | 0 | 0 |

All recorded failures are Gamma-MAP fits with no active dipoles at the frozen alpha. The inverse parameters remain frozen.

Existing Maskface schedules, resolved configurations, EEG input fingerprints and individual results are under `localize_mi_average_seven/outputs/03_maskface_reconstruct_no_digitization/`. LOSO and Single Reference share that checkpoint. The pooled checkpoint is under `localize_mi_average_seven/outputs/10_pooled_no_digitization/`. Its ledger includes the full schedule and parameters. The pooled candidate audit, selected settings and resolved selection snapshot are under `cross_subject_fsaverage/template_montage_no_digitization/outputs/11_pooled_no_digitization/`. Pooled selection uses the existing all-pass reliability screen and ranking by mean participant median, with pooled median, pooled mean and configuration key as tie-breakers.

The analysis audits both forward manifests and FIFs, the Maskface BEM, execution summary counts, terminal fit identities, frozen configurations, archived EEG and numerical policy hashes, and the recorded preprocessing and source-selection fields on jointly successful fits. The original fsaverage wrapper supports only fsaverage. Its differences from the later shared wrapper were reviewed against the archived source. The numerical dispatch and EEG preparation are shared, and wrapper changes cover model and path handling and model-specific coordinate export. The same audited stimulation reference table is used for both models, and the archived fsaverage distances are reproduced.

## Ubuntu commands

Run from the repository root in the environment used to produce the existing runs. The runners verify the frozen inputs and require MNE 1.12.1. Reconstruction commands below are for optional reproduction in fresh output roots. The completed checkpoints are the inputs to the summary and comparison commands.

```bash
export MNE_DONTWRITE_HOME=true
export MPLCONFIGDIR=/tmp/maskface-hydrocel-mpl
py=.venv/bin/python
dataset=data/Localize-MI
mask=localize_mi_average_seven
fs=cross_subject_fsaverage/template_montage_no_digitization
forward="$mask/outputs/02_maskface_forward_no_digitization"
single="$mask/outputs/14_single_reference_reproduction"
pooled="$mask/outputs/15_all_seven_pooled_reproduction"
runner="$fs/scripts/03_reconstruct.py"
pool_runner="$mask/maskface_template/10_pooled_no_digitization/01_run_pooled.py"
analysis="$mask/maskface_template/13_fixed_hydrocel_comparison/01_analyze.py"

# Audit completed archives without fitting.
"$py" "$analysis" --phase audit

# 1. Single Reference pilot, twelve methods for one test run and one other reference.
"$py" "$runner" --phase reconstruct --resume --dataset "$dataset" \
  --forward-root "$forward" --output-root "$single" --strategy Single-reference \
  --test-subject sub-01 --run run-01 --reference-subject sub-02 --quiet

# 2. All Single Reference fits. Any completed pilot fits in this root are reused.
"$py" "$runner" --phase reconstruct --resume --dataset "$dataset" \
  --forward-root "$forward" --output-root "$single" --strategy Single-reference --quiet

# 3. All-Seven pooled pilot, twelve methods for the same test run.
"$py" "$pool_runner" --phase reconstruct --dataset "$dataset" --output-root "$pooled" \
  --test-subject sub-01 --run run-01 --quiet

# 4. All pooled fits. Any completed pilot fits in this root are reused.
"$py" "$pool_runner" --phase reconstruct --dataset "$dataset" --output-root "$pooled" --quiet

# 5. Generate statistics from the completed archives.
"$py" "$analysis" --phase summaries

# 6. Generate final matched tables and figures from the completed archives.
"$py" "$analysis" --phase compare
```

The shared Single Reference runner writes the original full 5,124-row schedule, with the LOSO rows left pending in the optional reproduction directory. It executes only Single Reference rows under the commands above. For a plan-only preflight, change `--phase reconstruct` to `--phase plan`. The analysis exports a 24-row pilot schedule covering all twelve methods in each arm and records archived fit status. To regenerate analysis in another location, pass a fresh directory directly under `localize_mi_average_seven/outputs` using `--output-root`.

## Outputs and analysis units

- `outputs/13_fixed_hydrocel_summaries/` contains fit coverage, Maskface fit and run diagnostics, method statistics, participant statistics and mean and median rankings.
- `outputs/13_fixed_hydrocel_compare/` adds exact fit matches and failure reasons, matched run diagnostics, matched model statistics and deltas, participant statistics, and boxplots. The analysis manifest records input checksums and matching keys.
- Maskface method statistics use successful individual fits. Participant statistics and rankings use one value per run and method. Single Reference uses the median only when all six reference fits succeeded, as in the existing fsaverage strategy comparison. In matched analyses all six fits must succeed for both models before either contributes a run-level result. The fit table retains all rows and leaves missing distances blank.
- The Maskface strategy boxplot uses run–method units present in all three Maskface strategies. Each anatomical comparison uses the matched runs for that strategy.

## Scientific limitations

Average-Seven contains MRI contributions from all seven participants. LOSO holds out the test participant from inverse parameter selection only. That participant still contributes to the anatomical template. All-Seven pooled selection is in-sample. The HydroCel-to-Localize-MI channel correspondence remains `ASSUMED_UNVERIFIED`. Maskface anatomical approval remains pending. Distances in millimetres are unregistered HEAD-coordinate diagnostics. Anatomical localization error has not been validated.
