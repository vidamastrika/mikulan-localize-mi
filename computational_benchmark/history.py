"""Investigate the historical Script 27 ECD and Champagne mismatches."""
import statistics

from common import MANIFEST, RAW, digest, read_csv, read_json, write_json
from inventory import OUT, WITHIN, relative_or_absolute


def compare_original_and_rerun():
    methods = ("Continuous-ECD", "Champagne")
    selection = {
        row["method"]: row["configuration_key"]
        for row in read_csv(WITHIN / "complete_all_pass/tables/01_selected_configuration_definitions.csv")
        if row["method"] in methods
    }
    original = {}
    for row in read_csv(WITHIN / "all_methods_all_pass_configurations.csv"):
        if selection.get(row["method"]) == row["configuration_key"]:
            original[row["subject"], row["run"], row["method"]] = row
    history = OUT / "27_within_subject_runtime"
    result = {}
    pairs = {}
    for method, directory in zip(methods, ("05_continuous-ecd", "10_champagne")):
        attempt = read_json(history / directory / "complete.json")
        candidates = sorted((history / directory).glob("*/results/*/grid_results.csv"))
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous Script 27 archived attempts: {candidates}")
        entries = [(original[r["subject"], r["run"], method], r) for r in read_csv(candidates[0])]
        deltas = [abs(float(old["localization_distance_mm"]) - float(new["localization_distance_mm"]))
                  for old, new in entries]
        changed = [(old, new) for (old, new), delta in zip(entries, deltas) if delta > 1e-6]
        result[method] = dict(
            n_compared=len(entries), max_delta_mm=max(deltas),
            median_mismatch_mm=statistics.median(x for x in deltas if x > 1e-6),
            exceeds={str(threshold): sum(x > threshold for x in deltas) for threshold in (1e-6, .01, .1, 1)},
            changed_peak_vertices=sum(float(a["peak_vertex"]) != float(b["peak_vertex"])
                                      for a, b in changed) if method == "Champagne" else None,
            changed_peak_time=sum(abs(float(a["selected_time_ms"])-float(b["selected_time_ms"])) > 1e-6
                                  for a, b in changed),
            same_covariance_method=sum(a["covariance_method"] == b["covariance_method"]
                                       for a, b in changed),
            archived_rerun_wall_seconds=attempt.get("wall_seconds"),
        )
        pairs[method] = next((old, new) for old, new in entries
                             if (old["subject"], old["run"]) == ("sub-01", "run-01"))
    return result, pairs


def investigate(out):
    """Run after the pilot so diagnostics cannot compete with timed executions."""
    import os
    import sys
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(MNE_DONTWRITE_HOME="true", MNE_FORCE_SERIAL="true")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mikulan-computational-benchmark-mpl")
    sys.dont_write_bytecode = True

    import contextlib
    import warnings

    import mne
    import numpy as np
    from threadpoolctl import threadpool_info, threadpool_limits

    from adapters import Adapters

    warnings.filterwarnings("ignore")
    mne.set_log_level("ERROR")
    comparisons, pairs = compare_original_and_rerun()
    old_ecd, rerun_ecd = pairs["Continuous-ECD"]
    old_path, new_path = map(relative_or_absolute, (old_ecd["bem_file"], rerun_ecd["bem_file"]))
    original_bem, rebuilt_bem = (mne.read_bem_solution(path, verbose=False) for path in (old_path, new_path))
    bem = dict(
        original_path=str(old_path), rebuilt_path=str(new_path),
        original_sha256=digest(old_path), rebuilt_sha256=digest(new_path),
        max_abs_solution_difference=float(np.max(np.abs(original_bem["solution"] - rebuilt_bem["solution"]))),
        max_abs_surface_vertex_difference_m=max(float(np.max(np.abs(a["rr"] - b["rr"])))
            for a, b in zip(original_bem["surfs"], rebuilt_bem["surfs"])),
        original_distance_mm=float(old_ecd["localization_distance_mm"]),
        script27_distance_mm=float(rerun_ecd["localization_distance_mm"]),
    )
    del original_bem, rebuilt_bem
    manifest = read_json(out / MANIFEST)
    def job_key(row):
        return tuple(row[field] for field in ("scenario", "subject", "run", "method"))

    within_key = ("within", "sub-01", "run-01", "Champagne")
    keys = {within_key}
    keys.update(job_key(r) for r in read_csv(out / RAW)
                if r["method"] == "Champagne" and r["absolute_distance_delta_mm"]
                and float(r["absolute_distance_delta_mm"]) > 1)
    rerun_checks = []
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
        adapter = Adapters(manifest)
        original_rng = np.random.get_state()
        try:
            for job in (row for row in manifest["jobs"] if job_key(row) in keys):
                settings = ((1, 0), (1, 42), (2, 0), (4, 0)) if job_key(job) == within_key else ((1, 0), (4, 0))
                for threads, seed in settings:
                    with threadpool_limits(limits=threads):
                        np.random.seed(seed)
                        before = np.random.get_state()
                        inputs = adapter.prepare(job)
                        peak = adapter.reconstruct(job, inputs)
                        distance = adapter.evaluate(job, inputs, peak)
                        after = np.random.get_state()
                        rerun_checks.append(dict(
                            scenario=job["scenario"], subject=job["subject"], run=job["run"],
                            requested_threads=threads, effective_pools={p["prefix"]: p["num_threads"]
                                for p in threadpool_info()}, diagnostic_seed=seed,
                            peak_vertex=peak[1], peak_time_s=peak[2], distance_mm=distance,
                            archive_distance_mm=job["archived_localization_distance_mm"],
                            numpy_legacy_rng_state_advanced=not (
                                np.array_equal(before[1], after[1]) and before[2:] == after[2:]),
                        ))
        finally:
            np.random.set_state(original_rng)
    old_champagne, rerun_champagne = pairs["Champagne"]
    write_json(out / "script27_discrepancy_investigation.json", dict(
        archive_comparisons=comparisons, ecd_bem_comparison_sub01_run01=bem,
        champagne_sensitivity_sub01_run01=dict(
            original_distance_mm=float(old_champagne["localization_distance_mm"]),
            original_peak_vertex=int(float(old_champagne["peak_vertex"])),
            script27_distance_mm=float(rerun_champagne["localization_distance_mm"]),
            script27_peak_vertex=int(float(rerun_champagne["peak_vertex"])),
            attempts=rerun_checks,
        )))
