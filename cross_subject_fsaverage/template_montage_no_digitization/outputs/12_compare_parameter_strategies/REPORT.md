# fsaverage parameter strategy comparison

All strategies use the same fixed HydroCel-256 montage and fsaverage forward. Each run and method contributes one value per strategy. Single Reference uses the median of the six fits. The matched comparison requires six successful Single Reference fits and successful pooled and LOSO fits.

729 of 732 run–method pairs met this rule.

| Strategy | Median (mm) | Q1–Q3 (mm) | Passed fits | Failed fits |
|---|---:|---:|---:|---:|
| Pooled | 34.92 | 23.52–47.36 | 732 | 0 |
| LOSO | 34.52 | 23.24–47.36 | 732 | 0 |
| Single Reference | 33.45 | 24.36–46.55 | 4,387 | 5 |

## Median diagnostic distance by method

| Method | Matched runs | Pooled (mm) | LOSO (mm) | Single Reference (mm) |
|---|---:|---:|---:|---:|
| MNE | 61 | 38.16 | 38.16 | 37.63 |
| dSPM | 61 | 27.18 | 25.55 | 26.59 |
| sLORETA | 61 | 36.46 | 34.40 | 34.19 |
| eLORETA | 61 | 32.50 | 35.35 | 31.83 |
| Continuous-ECD | 61 | 32.08 | 32.08 | 31.45 |
| RAP-MUSIC | 61 | 34.03 | 30.99 | 30.39 |
| LCMV | 61 | 36.08 | 37.79 | 34.68 |
| MxNE | 61 | 37.38 | 36.46 | 31.82 |
| irMxNE | 61 | 37.30 | 36.49 | 35.36 |
| Gamma-MAP | 58 | 35.86 | 35.54 | 40.06 |
| Champagne | 61 | 34.52 | 33.15 | 34.06 |
| SESAME | 61 | 27.67 | 25.55 | 27.67 |

Distances are unregistered HEAD-coordinate diagnostics. Pooled parameter selection used all seven subjects, so its results are in-sample.

- [Statistics by method](01_strategy_statistics.csv)
- [Paired differences](02_paired_differences.csv)
- [Fit and cohort coverage](03_fit_coverage.csv)
- [Boxplots by method](05_boxplots_by_method.png)
- [Overall boxplot](06_boxplot_all_methods.png)
