#!/usr/bin/env python3
"""Apply the frozen fsaverage pooled settings to the fixed Maskface forward."""
import argparse
from contextlib import nullcontext, redirect_stdout
import fcntl
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd

EXPERIMENT = Path(__file__).resolve().parents[2]
REPO = EXPERIMENT.parent
VARIANT = REPO / 'cross_subject_fsaverage/template_montage_no_digitization'
SELECTION = VARIANT / 'outputs/11_pooled_no_digitization/03_pooled_selection.json'
OUTPUT = EXPERIMENT / 'outputs/10_pooled_no_digitization'


def reconstruct(shared, args):
    hashes = {}

    def verify(path, expected=None):
        path = Path(path).resolve()
        checksum = shared.digest(path)
        shared.require(expected is None or checksum == expected, f'Input changed: {path}')
        hashes[str(path)] = checksum
        return path

    fsaverage_frozen = json.loads(verify(
        SELECTION.parent / 'fsaverage/06_frozen_run_manifest.json').read_text())
    pooled = json.loads(verify(SELECTION, fsaverage_frozen['input_sha256'][str(SELECTION)]).read_text())
    configs = pooled['configurations']
    shared.require(set(configs) == set(shared.METHODS), 'Expected 12 pooled configurations')
    froot = EXPERIMENT / 'outputs/02_maskface_forward_no_digitization'
    fm = json.loads(verify(froot / '01_forward_manifest.json').read_text())
    model = 'average_seven_maskface'
    shared.require(fm['status'] == 'PASS_EXPLORATORY_FORWARD_NUMERICAL_ONLY'
                   and fm.get('model_subject', 'fsaverage') == model, 'Wrong or incomplete forward')
    forward = verify(fm['forward_path'], fm['forward_sha256'])
    for path, checksum in fm['input_sha256'].items():
        verify(path, checksum)
    prep_paths = [Path(p) for p in fm['input_sha256'] if Path(p).name == '01_experiment_manifest.json']
    shared.require(len(prep_paths) == 1, 'Expected one frozen preparation manifest')
    prep_path = prep_paths[0]
    prep = json.loads(prep_path.read_text())

    def snapshot(suffix):
        items = [r for r in prep['source_inventory'] if r['copy_path'].endswith(suffix)]
        shared.require(len(items) == 1, f'Expected one frozen input for {suffix}')
        return verify(items[0]['copy_path'], items[0]['sha256'])

    base = '/policy_code/cross_subject_no_warp/source/03_solver_code/'
    sources = {role: snapshot(base + suffix) for role, suffix in [
        ('grid', 'scripts/09_full_parameter_grid.py'), ('pilot', 'scripts/19_next_method_pilot.py'),
        ('io', 'src/localize_mi/io.py'), ('inverse', 'src/localize_mi/inverse.py')]}
    sources['engine'] = snapshot('/policy_code/cross_subject_no_warp/scripts/03_run_localization.py')
    sources['capacity'] = verify(Path(shared.__file__).with_name('sesame_capacity_compat.py'))
    verify(Path(shared.__file__))
    verify(Path(__file__))
    resources = {r['role']: r for r in prep['fsaverage_resources']}
    bem_path = fm.get('bem_solution', resources['bem_solution']['path'])
    bem = verify(bem_path, fm['input_sha256'][bem_path])
    provenance = json.loads(verify(prep_path.parent / '07_coordinate_transform_provenance.json').read_text())
    matrix = np.asarray(fm.get('head_to_model_mri', provenance['head_to_fsaverage_mri']), dtype=float)
    coords = verify(froot / '04_template_sensor_coordinates.csv',
                    hashes[str((prep_path.parent / '06_sensor_scalp_geometry_qa.csv').resolve())])
    geometry = pd.read_csv(coords)
    fid = snapshot('/01_montage/fsaverage_geometry/fsaverage-trans.fif')
    subsets = json.loads(verify(fid.parents[1] / 'template_nominal_subsets.json').read_text())['subsets']
    schedule = pd.read_csv(verify(froot / '02_frozen_reconstruction_schedule.csv',
                                  hashes[str((prep_path.parent / '02_planned_reconstruction_schedule.csv').resolve())]))
    runs = sorted(set(zip(schedule.test_subject, schedule.run)))
    shared.require(len(runs) == 61 and [list(pair) for pair in runs] == pooled['runs'], 'Pooled run coverage differs')

    dataset = args.dataset.resolve()
    inventory = {}
    for subject, run in runs:
        stem = dataset / 'derivatives/epochs' / subject / 'eeg' / f'{subject}_task-seegstim_{run}'
        inventory[subject, run] = [verify(f'{stem}_{suffix}') for suffix in
                                  ('epochs.npy', 'channels.tsv', 'epochs.tsv', 'epochs.json')]
    import importlib.metadata as metadata
    versions = {p.metadata['Name'].lower(): p.version for p in metadata.distributions()
                if p.metadata['Name'].lower() in {'mne', 'numpy', 'pandas', 'scipy', 'sesameeg', 'invertmeeg'}}
    shared.require(versions.get('mne') == '1.12.1', 'Expected MNE 1.12.1')
    fingerprint = dict(input_sha256=hashes, versions=versions, model=model, assessment='in_sample',
                       dataset=str(dataset), individual_geometry_used=False)
    jobs = {(s, r, m): dict(test_subject=s, run=r, method=m, model_subject=model,
                            strategy='Pooled-all-subjects', assessment='in_sample',
                            configuration_key=configs[m]['configuration_key'],
                            configuration_parameters=json.dumps(configs[m]['parameters'], sort_keys=True),
                            localization_error_valid=False, status='PENDING', failure_reason='')
            for s, r in runs for m in shared.METHODS}
    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = out / '06_frozen_run_manifest.json'
        if frozen.exists():
            shared.require(json.loads(frozen.read_text()) == fingerprint, 'Resume inputs changed')
        else:
            shared.atomic_json(frozen, fingerprint)
        ledger = out / '01_execution_status.csv'
        if ledger.exists():
            records = pd.read_csv(ledger, keep_default_na=False).to_dict('records')
            restored = {(r['test_subject'], r['run'], r['method']): r for r in records}
            shared.require(set(restored) == set(jobs) and len(records) == 732, 'Invalid checkpoint coverage')
            jobs.update(restored)

        def checkpoint():
            frame = pd.DataFrame(jobs.values())
            shared.atomic_csv(ledger, frame)
            counts = frame.groupby(['method', 'status']).size().reset_index(name='count')
            shared.atomic_csv(out / '07_execution_summary.csv', counts)

        checkpoint()
        if args.phase == 'plan':
            print(f'PLAN_READY: 732 pooled jobs. {out}')
            return 0
        engine_args = SimpleNamespace(dataset=dataset, quiet=args.quiet, bem_root=bem.parent)
        engine = shared.make_engine(sources, forward, bem, geometry, subsets, engine_args, model)
        attempted = failed = 0
        for (subject, run, method), row in jobs.items():
            if (row['status'] != 'PENDING' or (args.test_subject and subject != args.test_subject)
                    or (args.run and run != args.run) or (args.method and method != args.method)):
                continue
            started = time.perf_counter()
            try:
                if engine.last_run != (subject, run):
                    for path in inventory[subject, run]:
                        shared.require(shared.digest(path) == hashes[str(path)], f'EEG input changed: {path}')
                with open(os.devnull, 'w') as sink, (redirect_stdout(sink) if args.quiet else nullcontext()):
                    row.update(engine.solve(row, configs[method]['parameters']))
                head = np.array([row[f'estimated_head_{axis}_mm'] for axis in 'xyz'])
                shared.require(np.isfinite(head).all(), 'Nonfinite estimate')
                mapped = matrix[:3, :3] @ head + 1000 * matrix[:3, 3]
                row.update({f'estimated_maskface_mri_{axis}_mm': float(v)
                            for axis, v in zip('xyz', mapped)})
                row.update(status='PASS', coordinate_frame='template_head',
                           model_coordinate_frame='MRI surface RAS', localization_error_valid=False)
            except Exception as exc:
                row.update(status='FAIL', failure_reason=f'{type(exc).__name__}: {exc}')
                failed += 1
                with (out / '04_failure_tracebacks.log').open('a') as log:
                    log.write(f'{subject} {run} {method}\n{traceback.format_exc()}\n')
            row['runtime_seconds'] = time.perf_counter() - started
            checkpoint()
            attempted += 1
            print(f'{subject} {run} {method}: {row["status"]} {row["failure_reason"]}', flush=True)
        print(f'Attempted {attempted}; failures {failed}. {out}')
        return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', default='plan', choices=['plan', 'reconstruct'])
    parser.add_argument('--output-root', type=Path, default=OUTPUT)
    parser.add_argument('--dataset', type=Path, default=REPO / 'data/Localize-MI')
    parser.add_argument('--test-subject')
    parser.add_argument('--run')
    parser.add_argument('--method')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    if EXPERIMENT / 'outputs' not in args.output_root.parents:
        parser.error('Use an output directory under localize_mi_average_seven/outputs')
    import importlib.util
    import sys
    path = VARIANT / 'scripts/03_reconstruct.py'
    spec = importlib.util.spec_from_file_location('pooled_template_reconstruction', path)
    shared = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = shared
    spec.loader.exec_module(shared)
    return reconstruct(shared, args)


if __name__ == '__main__':
    raise SystemExit(main())
