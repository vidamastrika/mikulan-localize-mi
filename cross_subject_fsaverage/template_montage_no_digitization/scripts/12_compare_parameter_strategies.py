#!/usr/bin/env python3
"""Compare pooled, LOSO, and Single Reference on the fixed fsaverage forward."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs'
KEY = ['test_subject', 'run', 'method']
METHODS = ['MNE', 'dSPM', 'sLORETA', 'eLORETA', 'Continuous-ECD', 'RAP-MUSIC',
           'LCMV', 'MxNE', 'irMxNE', 'Gamma-MAP', 'Champagne', 'SESAME']
STRATEGIES = ['Pooled', 'LOSO', 'Single Reference']
COLORS = ['#9B507E', '#39759F', '#BA782F']


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def distances(frame, refs):
    joined = frame.merge(refs, on=KEY[:2], validate='many_to_one', how='left')
    passed = joined.status.eq('PASS')
    good = joined.loc[passed]
    require(good.coordinate_audit.eq('PASS_NUMERICAL').all()
            and good.stimulation_pair.eq(good.gt_stimulation_pair).all()
            and good.hemisphere.eq(good.gt_hemisphere).all(), 'Stimulation reference mismatch')
    require(good.coordinate_frame.eq('template_head').all()
            and good.coordinate_units.eq('mm').all(), 'Unexpected estimate coordinates')
    xyz = good[[f'estimated_head_{axis}_mm' for axis in 'xyz']].to_numpy(float)
    truth = good[[f'gt_head_{axis}_mm' for axis in 'xyz']].to_numpy(float)
    require(np.isfinite(xyz).all() and np.isfinite(truth).all(), 'Nonfinite coordinate')
    joined['distance_mm'] = np.nan
    joined.loc[passed, 'distance_mm'] = np.linalg.norm(xyz - truth, axis=1)
    return joined


def summary(values):
    return dict(n=len(values), mean_mm=values.mean(), sd_mm=values.std(),
                median_mm=values.median(), q25_mm=values.quantile(.25),
                q75_mm=values.quantile(.75), min_mm=values.min(), max_mm=values.max())


def boxes(ax, data):
    result = ax.boxplot(data, widths=.58, patch_artist=True,
                        medianprops=dict(color='#202124', linewidth=1.5),
                        flierprops=dict(marker='o', markersize=2, alpha=.35, markeredgewidth=.5))
    for box, color in zip(result['boxes'], COLORS, strict=True):
        box.set(facecolor=color, alpha=.7, linewidth=.8)
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)


def plot(out, matched):
    fig, axes = plt.subplots(3, 4, figsize=(13, 9), sharey=True, layout='constrained')
    for ax, method in zip(axes.flat, METHODS):
        group = matched[matched.method.eq(method)]
        boxes(ax, [group[s] for s in STRATEGIES])
        ax.set_xticks([])
        ax.set_title(f'{method} (n={len(group)})', fontsize=10)
    fig.suptitle('fsaverage with fixed electrodes · paired parameter strategies')
    fig.supylabel('Unregistered HEAD diagnostic distance (mm)')
    for ax in axes[-1]:
        ax.set_xticks([1, 2, 3], ['Pooled', 'LOSO', 'Single ref.'], fontsize=8)
    fig.savefig(out / '05_boxplots_by_method.png', dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    boxes(ax, [matched[s] for s in STRATEGIES])
    ax.set_xticks([1, 2, 3], STRATEGIES)
    ax.set_ylabel('Unregistered HEAD diagnostic distance (mm)')
    ax.set_title(f'fsaverage · {len(matched)} matched run–method pairs')
    fig.savefig(out / '06_boxplot_all_methods.png', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=OUTPUT / '12_compare_parameter_strategies')
    out = parser.parse_args().output_root.resolve()
    require(OUTPUT.resolve() in out.parents and not out.exists(),
            'Choose a fresh output directory inside the fsaverage no-digitization outputs')
    diag = OUTPUT / '04_evaluate_diagnostics'
    pooled_root = OUTPUT / '11_pooled_no_digitization/fsaverage'
    pooled_file = pooled_root / '01_execution_status.csv'
    prior_file = diag / '01_run_level_diagnostics.csv'
    reference_file = diag / '02_ground_truth_diagnostic_reference.csv'
    forward_file = OUTPUT / '02_template_forward_assumed_v1/01_forward_manifest.json'
    pooled_manifest = pooled_root / '06_frozen_run_manifest.json'
    hashes = {str(p): digest(p) for p in
              (pooled_file, prior_file, reference_file, forward_file, pooled_manifest, Path(__file__))}
    pooled = pd.read_csv(pooled_file, low_memory=False)
    prior = pd.read_csv(prior_file, low_memory=False)
    refs = pd.read_csv(reference_file)
    forward = json.loads(forward_file.read_text())
    frozen = json.loads(pooled_manifest.read_text())
    require(frozen['input_sha256'][str(forward_file)] == hashes[str(forward_file)]
            and prior.forward_sha256.eq(forward['forward_sha256']).all(), 'The strategies used different forwards')
    require(len(refs) == 61 and not refs.duplicated(KEY[:2]).any(), 'Expected 61 unique reference runs')
    require(len(pooled) == 732 and not pooled.duplicated(KEY).any()
            and pooled.strategy.eq('Pooled-all-subjects').all() and pooled.assessment.eq('in_sample').all(),
            'Invalid pooled schedule')
    require(set(pooled.method) == set(METHODS) and len(prior) == 5124
            and set(prior.strategy) == {'LOSO', 'Single-reference'}, 'Unexpected methods or strategies')
    require(all(frame.model_subject.eq('fsaverage').all()
                and frame.status.isin(['PASS', 'FAIL']).all() for frame in (pooled, prior)),
            'Complete fsaverage ledgers required')
    p = distances(pooled, refs)
    old = distances(prior.drop(columns=[c for c in refs if c not in KEY[:2] and c in prior]), refs)
    require(np.allclose(old.distance_mm, old.diagnostic_distance_mm, equal_nan=True),
            'Original no-warp diagnostics could not be reproduced')
    l = old[old.strategy.eq('LOSO')]
    r = old[old.strategy.eq('Single-reference')]
    require(len(l) == 732 and not l.duplicated(KEY).any() and len(r) == 4392
            and not r.duplicated(KEY + ['reference_subject']).any(), 'Unexpected prior job identities')
    known_subjects = set(refs.test_subject)
    require(len(known_subjects) == 7 and set(r.reference_subject) == known_subjects
            and not r.reference_subject.eq(r.test_subject).any()
            and r.groupby(KEY).size().eq(6).all(), 'Expected six other references per run and method')
    aggregated = r.groupby(KEY).distance_mm.agg(single_reference_passes='count', median='median')
    aggregated['Single Reference'] = aggregated['median'].where(aggregated.single_reference_passes.eq(6))

    runs = (p.set_index(KEY).distance_mm.rename('Pooled').to_frame()
            .join(l.set_index(KEY).distance_mm.rename('LOSO'), how='outer')
            .join(aggregated.drop(columns='median'), how='outer'))
    require(len(runs) == 732 and not runs.single_reference_passes.isna().any(), 'Run coverage differs')
    runs['matched_all_strategies'] = runs[STRATEGIES].notna().all(axis=1)
    runs = runs.reset_index()
    matched = runs[runs.matched_all_strategies]
    stats, deltas = [], []
    for method in ['All methods', *METHODS]:
        group = matched if method == 'All methods' else matched[matched.method.eq(method)]
        for name in STRATEGIES:
            stats.append(dict(method=method, strategy=name, **summary(group[name])))
        for first, second in [('Pooled', 'LOSO'), ('Pooled', 'Single Reference'), ('LOSO', 'Single Reference')]:
            delta = group[first] - group[second]
            close = delta.abs().le(1e-6)
            deltas.append(dict(method=method, first=first, second=second, **summary(delta),
                               smaller=int(delta.lt(-1e-6).sum()),
                               tied=int(close.sum()), larger=int(delta.gt(1e-6).sum())))
    coverage = []
    for name, frame in zip(STRATEGIES, [p, l, r]):
        for method in ['All methods', *METHODS]:
            fits = frame if method == 'All methods' else frame[frame.method.eq(method)]
            unit = runs if method == 'All methods' else runs[runs.method.eq(method)]
            coverage.append(dict(method=method, strategy=name, planned_fits=len(fits),
                                 passed_fits=int(fits.status.eq('PASS').sum()),
                                 failed_fits=int(fits.status.eq('FAIL').sum()),
                                 available_run_method_units=int(unit[name].notna().sum()),
                                 matched_run_method_units=int(unit.matched_all_strategies.sum())))
    require(all(digest(Path(p)) == h for p, h in hashes.items()), 'Input changed during comparison')
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(stats).to_csv(out / '01_strategy_statistics.csv', index=False, float_format='%.6f')
    pd.DataFrame(deltas).to_csv(out / '02_paired_differences.csv', index=False, float_format='%.6f')
    pd.DataFrame(coverage).to_csv(out / '03_fit_coverage.csv', index=False)
    runs.to_csv(out / '04_run_method_distances.csv', index=False, float_format='%.6f')
    plot(out, matched)
    (out / '07_comparison_manifest.json').write_text(json.dumps(dict(
        input_sha256=hashes, forward_sha256=forward['forward_sha256'], planned_units=len(runs),
        matched_units=len(matched), single_reference_policy='median of all six successful fits',
        endpoint='unregistered template HEAD to test HEAD diagnostic distance in mm',
        pooled_assessment='in_sample', localization_error_valid=False), indent=2) + '\n')
    report = ['# fsaverage parameter strategy comparison', '',
              'All strategies use the same fixed HydroCel-256 montage and fsaverage forward. '
              'Each run and method contributes one value per strategy. Single Reference uses the '
              'median of the six fits. The matched comparison requires six successful Single Reference '
              'fits and successful pooled and LOSO fits.', '',
              f'{len(matched)} of {len(runs)} run–method pairs met this rule.', '',
              '| Strategy | Median (mm) | Q1–Q3 (mm) | Passed fits | Failed fits |',
              '|---|---:|---:|---:|---:|']
    for s, c in zip(stats[:3], coverage[::len(METHODS) + 1]):
        report.append(f"| {s['strategy']} | {s['median_mm']:.2f} | {s['q25_mm']:.2f}–{s['q75_mm']:.2f} | "
                      f"{c['passed_fits']:,} | {c['failed_fits']:,} |")
    report += ['', '## Median diagnostic distance by method', '',
               '| Method | Matched runs | Pooled (mm) | LOSO (mm) | Single Reference (mm) |',
               '|---|---:|---:|---:|---:|']
    for index, method in enumerate(METHODS, 1):
        block = stats[index * 3:index * 3 + 3]
        medians = ' | '.join(f"{entry['median_mm']:.2f}" for entry in block)
        report.append(f"| {method} | {block[0]['n']} | {medians} |")
    report += ['', 'Distances are unregistered HEAD-coordinate diagnostics. Pooled parameter '
               'selection used all seven subjects, so its results are in-sample.', '',
               '- [Statistics by method](01_strategy_statistics.csv)',
               '- [Paired differences](02_paired_differences.csv)',
               '- [Fit and cohort coverage](03_fit_coverage.csv)',
               '- [Boxplots by method](05_boxplots_by_method.png)',
               '- [Overall boxplot](06_boxplot_all_methods.png)']
    (out / 'REPORT.md').write_text('\n'.join(report) + '\n')
    print(f'{len(matched)}/{len(runs)} matched run–method pairs. {out}')


if __name__ == '__main__':
    main()
