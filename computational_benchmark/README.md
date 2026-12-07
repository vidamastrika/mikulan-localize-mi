# EEG source-localization computational benchmark

The benchmark plans 732 executions per scenario per repetition. Its unit of analysis is one participant, EEG run, and inverse method. The four scenarios share the same 61 released EEG runs across seven participants. The benchmark preserves the final selected settings and the coordinate procedure of each scenario.

| Scenario selector | Frozen configuration and archive | Model and distance policy |
| --- | --- | --- |
| `within` | Script 26 complete all-pass selections and `all_methods_all_pass_configurations.csv`. Scripts 09, 15 and 23 supply the numerical routines. Script 27 provides historical rerun evidence. | Released individual forward. Selected density and sub-01 nominal subsets. Euclidean distance in the participant's released surface/MRI coordinates. |
| `no-warp` | Final reference-based LOSO cross rows in `cross_subject_no_warp/outputs/06_evaluate_localization/03_primary_localization.csv`, checked against the final merged archive and resolved fold configurations. | Reference participant forward and montage geometry. Euclidean separation between native reference and held-out HEAD coordinates. |
| `fsaverage` | LOSO rows from the fixed-montage `04_evaluate_diagnostics` archive, checked against `03_reconstruct_assumed_v1`. | Fixed HydroCel-256 geometry and fsaverage forward, with run-specific good channels and selected subsets. Euclidean separation between template and held-out HEAD coordinates. |
| `average-seven` | LOSO rows from `13_fixed_hydrocel_compare/02_maskface_fit_diagnostics.csv`, the source for the final manuscript LOSO subsection, checked against `03_maskface_reconstruct_no_digitization`. | Same fixed HydroCel geometry and selected LOSO subsets, with the Maskface Average-Seven forward. Same unregistered HEAD distance definition as fsaverage. |

The three cross-subject distances are coordinate diagnostics. The template channel correspondence is assumed and unverified. Average-Seven includes MRI data from all seven participants. Its LOSO design holds out participants for inverse parameter selection. No-warp includes the archived Gamma-MAP failure on `sub-05/run-08`. The fit remains in the plan and has a missing archive distance. Single-reference, pooled and sensitivity rows are filtered out.

## Running the pilot

Run from the repository root. Use the existing Linux virtual environment, released Localize-MI dataset, archived CSV/JSON files and prepared FIF resources. The audit resolves the default dataset symlink, reads the frozen paths, verifies the file hashes available in the archives, and hashes the full input inventory. The original environment used MNE 1.12.1, NumPy 2.5.2, SciPy 1.18.1, pandas 3.0.5, invertmeeg 1.1.0 and SESAMEEG 0.0.3. The run also requires the environment's MNE, SESAME and plotting dependencies, including threadpoolctl, h5py and Matplotlib. The original absolute external FIF paths must resolve on the machine. Place each new output directory inside `computational_benchmark/results/`. Pass `--dataset` to audit if the released dataset is installed elsewhere.

```bash
py=.venv/bin/python
b=computational_benchmark
out="$b/results/pilot"
"$py" "$b/01_audit_experimental_inputs.py" --output "$out"
"$py" "$b/02_prepare_benchmark.py" --output "$out"
"$py" "$b/03_run_benchmark.py" --output "$out" --case sub-01 run-01 --dry-run
"$py" "$b/03_run_benchmark.py" --output "$out" --case sub-01 run-01
"$py" "$b/04_validate_results.py" --output "$out" --verify-inputs --investigate-script27
"$py" "$b/05_summarize_timings.py" --output "$out"
"$py" "$b/06_visualize_timings.py" --output "$out"
PYTHONPATH="$b" "$py" -m unittest discover -s "$b/tests" -v
```

## Full run and resume

Start the full run after reviewing the pilot. Use a fresh output directory. The commands below schedule 2,928 jobs. For three repetitions, use `--repetitions 3` in the dry run, execution and resume commands.

```bash
py=.venv/bin/python
b=computational_benchmark
out="$b/results/full"
"$py" "$b/01_audit_experimental_inputs.py" --output "$out"
"$py" "$b/02_prepare_benchmark.py" --output "$out"
"$py" "$b/03_run_benchmark.py" --output "$out" --threads 1 --repetitions 1 --dry-run
"$py" "$b/03_run_benchmark.py" --output "$out" --threads 1 --repetitions 1
"$py" "$b/04_validate_results.py" --output "$out"
"$py" "$b/05_summarize_timings.py" --output "$out"
"$py" "$b/06_visualize_timings.py" --output "$out"
```

To resume an interrupted full run, keep its output and use the same audited files, code, Git HEAD, environment and settings.

```bash
.venv/bin/python computational_benchmark/03_run_benchmark.py \
  --output computational_benchmark/results/full --threads 1 --repetitions 1 --resume
```

`--case SUBJECT RUN`, repeatable `--scenario`, and repeatable `--method` narrow the plan on a fresh output and narrow PENDING work on resume. Repeatable `--repetition N` only selects which planned repetitions to execute. An exclusive writer lock and atomic CSV replacement protect the checkpoint. PASS and FAIL are terminal records. PENDING includes interrupted jobs that did not reach a checkpoint. A new output is required to remeasure a terminal case. A solver failure leaves a traceback in the timing CSV and preserves any completed stage times.

## Timing protocol

- **Input preparation** begins before loading the released EEG and prepared forward for each fit. It includes channel matching, referencing, selecting channels, creating epochs and the target evoked, and estimating the common noise covariance. Continuous-ECD loads its existing BEM in this stage. Within-subject ECD also loads its required fit transform. The no-warp adapter follows the original EEG loader, which opens the held-out participant's forward to initialize native EEG metadata before assigning the reference model's sensor coordinates.
- **Inverse reconstruction** begins after common inputs are available. It includes inverse operator or filter construction, method-specific covariance and solver initialization, whitening, normalization, fitting and application according to the corresponding original routine. It ends at the selected native source or dipole coordinate. The adapter keeps the cortical hemisphere peak and maximum-GOF dipole policies. No-warp and template dispatch come from the original numerical definitions with separate input and evaluation call boundaries.
- **Localization evaluation** starts after source selection. It retrieves the archived-policy ground truth, applies the needed coordinate transformations and calculates the original Euclidean distance. It excludes nearest-source and minimum-over-time diagnostics that are unrelated to the primary localization distance.
- The total is the sum of the three measured stages. Hashing, package setup and explicit imports, archive comparisons, writing, plotting and benchmark bookkeeping are excluded from stage timers. The session timer includes these orchestration costs within the runner invocation. Plotting and standalone audit/report scripts run separately.

The shared covariance uses MNE `auto` on −250 to −50 ms and target evoked cropping uses −2 to +2 ms. Each job loads EEG and a forward, builds fresh epochs and montage objects, and estimates covariance independently. Frozen parameter tables and template coordinate specifications are resolved before timing. LCMV computes its selected task-window covariance and constructs its filter in the inverse stage. SESAME initialization, seeded sampling and STC generation are timed. Template SESAME uses the archived capacity-only compatibility adaptation. Within-subject and no-warp use their original compatibility routines. Original inverse and residual-generation settings are retained. BLAS and OpenMP thread counts are configured before numerical imports and recorded in the environment file. Executions are serial. The OS page cache is uncontrolled, and the audit itself reads the files before execution. CPU frequency, system load and package-internal process initialization can affect timings.

Execution order is repetition, scenario, participant, run, and the method order specified in the benchmark. Repetitions are collapsed to the median within each scenario–participant–run–method combination before distributions are summarized. Accumulated time sums raw completed measurements. Stage-specific summaries retain completed stages of failed fits. A single pilot run per scenario is a coarse basis for extrapolating runtime across different participants and configurations.

## Outputs

All generated artifacts are written to the requested output directory under `computational_benchmark/results/` by default.

| Files | Contents |
| --- | --- |
| `01_input_inventory.csv`, `02_scenario_configuration_manifest.json` | Audit hashes, resolved resources, configuration and archive distance for every planned fit |
| `03_timing_boundary_audit.csv`, `04_software_hardware_environment.json` | Stage definitions, hardware, software, seeds and thread settings |
| `05_run_level_timings.csv` | Planned identities, three elapsed times, total, status, numerical comparison, peaks and tracebacks |
| `06_localization_reproduction_audit.csv`, `07_localization_reproduction_summary.csv` | Pairing and agreement at 10⁻⁶, 0.01, 0.1 and 1 mm |
| `08_method_timing_summary.csv` through `12_execution_summary.json` | Timing distributions, counts, raw accumulated time, and separate invocation wall times |
| `13_scenario_setup_overhead.csv` | Historical build timings when verified and provenance or availability of reused setup resources |
| `figures/` | Five figures in PDF and 600 dpi PNG, with the numeric CSV behind each figure |

`--investigate-script27` adds a separate JSON report from the historical comparisons, the original and rebuilt pilot BEM arrays, and controlled Champagne thread and random-state checks. These diagnostics run after the timed pilot and remain outside the benchmark timing summaries.

## Completed pilot on sub-01/run-01

All 48 fits passed with one numerical thread. The runner session took 1,011.32 s, including preflight and checkpointing. The sum of the three measured stages across the 48 fits was 1,000.58 s.

| Scenario | Successful fits | Computational seconds | Within 10⁻⁶ mm | Within 1 mm |
| --- | ---: | ---: | ---: | ---: |
| Within-subject | 12 / 12 | 261.72 | 10 / 12 | 11 / 12 |
| LOSO no-warp | 12 / 12 | 232.57 | 11 / 12 | 11 / 12 |
| LOSO fsaverage | 12 / 12 | 246.75 | 11 / 12 | 12 / 12 |
| LOSO Average-Seven | 12 / 12 | 259.53 | 11 / 12 | 12 / 12 |

Three Continuous-ECD differences were under 0.4 mm. Champagne differed by 6.691 mm within-subject and by 19.045 mm for no-warp, selecting a different cortical vertex in both cases. The one-run extrapolation is approximately 17 hours for one repetition on this machine. The full benchmark is awaiting pilot review.

The Champagne sensitivity probes reproduced both one-thread pilot distances. Within-subject Champagne returned 21.720, 8.269 and 23.459 mm at 1, 2 and 4 threads. No-warp Champagne returned 50.519 and 15.688 mm at 1 and 4 threads. Changing the within-subject NumPy seed from 0 to 42 at one thread left its result identical, and the probes observed no change to NumPy's legacy RNG state during the fits. These probes demonstrate thread sensitivity for this case. The original archive distances remained unreproduced.

Script 27's ECD mismatches had a maximum of 3.510 mm, and all 52 kept the same selected time. Its rebuilt pilot BEM had identical vertices and a maximum absolute solution-entry difference of 5.55 × 10⁻¹⁷ from the original archive BEM. The pilot reused a byte-identical copy of the original BEM. ECD differences therefore remain unresolved, with numerical sensitivity in the dipole optimizer and differences in execution environment as possible contributors. Script 27's 49 Champagne mismatches all changed peak vertex, with 43 exceeding 1 mm and a maximum of 65.988 mm.

The generated `results/pilot/` contains the raw ledger, all summaries, five figure exports and three diagnostic artifacts covering the execution plan, input integrity and Script 27 investigation. The measurement-code snapshot preserves the pilot runner version. Subsequent changes added stricter preflight and resume checks and reporting without changing the measured adapter calculations.
