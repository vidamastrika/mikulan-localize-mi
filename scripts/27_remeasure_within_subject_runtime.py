#!/usr/bin/env python3
"""Remeasure the 12 selected within-subject configurations, one method at a time."""
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/26_twelve_methods_comparison"
SELECTION = SOURCE / "complete_all_pass/tables/01_selected_configuration_definitions.csv"
ARCHIVE = SOURCE / "all_methods_all_pass_configurations.csv"
SCRIPTS = {
    9: "09_full_parameter_grid.py",
    15: "15_full_additional_method_grid.py",
    23: "23_full_next_method_grid.py",
}
FILTERS = {
    "MNE": (9, "loose depth snr"),
    "dSPM": (9, "loose depth snr"),
    "sLORETA": (9, "loose depth snr"),
    "eLORETA": (9, "loose depth snr"),
    "Continuous-ECD": (15, "ecd_min_dist=ecd_min_dist_mm"),
    "MxNE": (15, "mxne_alpha mxne_loose mxne_depth"),
    "RAP-MUSIC": (15, ""),
    "LCMV": (15, "lcmv_reg lcmv_window_ms=lcmv_window_half_ms "
                 "lcmv_covariance_method=lcmv_data_covariance_method lcmv_weight_norm"),
    "irMxNE": (23, "irmxne_alpha irmxne_loose irmxne_depth"),
    "Gamma-MAP": (23, "gamma_alpha gamma_loose gamma_xyz_same_gamma"),
    "Champagne": (23, "champagne_pruning_thresh"),
    "SESAME": (23, "sesame_fs"),
}
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def command(selected, dataset, output, case):
    method = selected["method"]
    number, filters = FILTERS[method]
    params = json.loads(selected["configuration_parameters"])
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / SCRIPTS[number]),
           "--dataset", str(dataset), "--method", method, "--montage", params["montage"], "--quiet"]
    cmd += ["--output-dir" if number == 9 else "--output-root", str(output)]
    cmd += ["--case", *case] if case else ["--all-runs"]
    for entry in filters.split():
        flag, _, field = entry.partition("=")
        cmd += ["--" + flag.replace("_", "-"), params[field or flag]]
    return cmd


def equivalent(actual, expected):
    if actual.casefold() == expected.casefold():
        return True
    if {actual.casefold(), expected.casefold()} in ({"1", "true"}, {"0", "false"}):
        return True
    try:
        return Decimal(actual) == Decimal(expected)
    except InvalidOperation:
        return False


def collect(result, selected, archive, wall, attempt):
    method = selected["method"]
    params = json.loads(selected["configuration_parameters"])
    records = read_rows(result) if result else []
    actual = {(row["subject"], row["run"]): row for row in records}
    if len(actual) != len(records) or not actual.keys() <= archive.keys():
        raise ValueError(f"{method}: unexpected or duplicate rerun cases")
    fits = []
    for (subject, run), original in sorted(archive.items()):
        row = actual.get((subject, run), {})
        status = row.get("status", "MISSING")
        error = row.get("error_message", "")
        seconds = row.get("runtime_seconds", "")
        distance = row.get("localization_distance_mm", "")
        delta = ""
        if status == "PASS":
            if row["method"] != method or any(
                not equivalent(row.get(field, ""), expected)
                for field, expected in params.items() if field != "method"
            ):
                raise ValueError(f"{method} {subject}/{run}: rerun parameters differ")
            if not math.isfinite(float(seconds)) or float(seconds) < 0:
                raise ValueError(f"{method} {subject}/{run}: invalid elapsed time")
            delta = float(distance) - float(original["localization_distance_mm"])
        fits.append({
            "subject": subject, "run": run, "method": method,
            "configuration_key": selected["configuration_key"], "status": status,
            "runtime_seconds": seconds, "archived_runtime_seconds": original["runtime_seconds"],
            "localization_distance_mm": distance,
            "archived_localization_distance_mm": original["localization_distance_mm"],
            "distance_delta_mm": delta, "localization_matches_1e_6_mm": abs(delta) <= 1e-6 if delta != "" else "",
            "error_message": error, "attempt": attempt.name,
        })
    passed = [float(r["runtime_seconds"]) for r in fits if r["status"] == "PASS"]
    return fits, {
        "method": method, "planned": len(fits), "pass": len(passed),
        "fail": sum(r["status"] == "FAIL" for r in fits),
        "missing": sum(r["status"] == "MISSING" for r in fits),
        "localization_mismatches": sum(r["localization_matches_1e_6_mm"] is False for r in fits),
        "mean_fit_seconds": statistics.mean(passed) if passed else "",
        "median_fit_seconds": statistics.median(passed) if passed else "",
        "sd_fit_seconds": statistics.stdev(passed) if len(passed) > 1 else "",
        "min_fit_seconds": min(passed) if passed else "",
        "max_fit_seconds": max(passed) if passed else "",
        "total_pass_fit_seconds": sum(passed), "method_wall_seconds": wall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/27_within_subject_runtime")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/Localize-MI")
    parser.add_argument("--case", nargs=2, metavar=("SUBJECT", "RUN"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    out = args.output_root.resolve()
    dataset = args.dataset.resolve(strict=True)
    selections = read_rows(SELECTION)
    if {r["method"] for r in selections} != FILTERS.keys() or len(selections) != 12:
        raise ValueError("Expected exactly 12 frozen selected configurations")
    env = dict(os.environ, MNE_DONTWRITE_HOME="true")
    env.setdefault("MPLCONFIGDIR", "/tmp/mikulan-script27-mpl")
    env.update(dict.fromkeys(THREAD_VARIABLES, str(args.threads)))
    if args.dry_run:
        for row in selections:
            subprocess.run([*command(row, dataset, out / "plan", args.case), "--dry-run"],
                           cwd=ROOT, env=env, check=True)
        return 0

    by_key = {r["configuration_key"]: r["method"] for r in selections}
    archived = {method: {} for method in FILTERS}
    with ARCHIVE.open(newline="") as file:
        for row in csv.DictReader(file):
            method = by_key.get(row["configuration_key"])
            if method is None:
                continue
            key = row["subject"], row["run"]
            if key in archived[method] or row["status"] != "PASS" or row["method"] != method:
                raise ValueError(f"Invalid archive row {method} {key}")
            archived[method][key] = row
    runs = set(archived["MNE"])
    if len(runs) != 61 or len({s for s, _ in runs}) != 7 or any(
        set(rows) != runs for rows in archived.values()
    ):
        raise ValueError("Expected the same 61 archived runs for all methods")
    if args.case:
        case = tuple(args.case)
        archived = {method: {case: rows[case]} for method, rows in archived.items()}

    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {
            "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
                             [SELECTION, ARCHIVE, Path(__file__).resolve(),
                              *(ROOT / "scripts" / name for name in SCRIPTS.values())]},
            "dataset": str(dataset), "case": args.case, "threads": args.threads,
            "python": sys.version, "platform": platform.platform(),
            "versions": {p: importlib.metadata.version(p) for p in
                         ("mne", "numpy", "scipy", "pandas", "sesameeg", "invertmeeg")},
            "configurations": selections,
            "planned_fits": sum(map(len, archived.values())),
            "timing_policy": "Serial method subprocesses. Per-fit elapsed time uses each original runner's timer. "
                             "Method wall time includes process startup, preparation, and output.",
        }
        manifest_path = out / "01_manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Run inputs changed; choose a fresh output root")
        write_json(manifest_path, manifest)
        session_start, start = now(), time.perf_counter()
        all_fits, all_stats = [], []
        failed = False
        for index, selected in enumerate(selections, 1):
            method = selected["method"]
            base = out / f"{index:02d}_{method.lower()}"
            base.mkdir(exist_ok=True)
            checkpoint = base / "complete.json"
            if checkpoint.exists():
                state = json.loads(checkpoint.read_text())
            else:
                attempt = base / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                attempt.mkdir()
                cmd = command(selected, dataset, attempt / "results", args.case)
                print(f"{now()} | {method} | starting | {attempt}", flush=True)
                method_start, started = now(), time.perf_counter()
                with (attempt / "execution.log").open("w") as log:
                    process = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                results = list((attempt / "results").rglob("grid_results.csv"))
                if len(results) > 1:
                    raise ValueError(f"{method}: multiple result files")
                state = {
                    "attempt": str(attempt.relative_to(out)),
                    "result": str(results[0].relative_to(out)) if results else None,
                    "command": cmd, "started_utc": method_start, "ended_utc": now(),
                    "wall_seconds": time.perf_counter() - started, "returncode": process.returncode,
                }
                write_json(attempt / "execution.json", state)
            rows, summary = collect(out / state["result"] if state["result"] else None,
                                    selected, archived[method], state["wall_seconds"], Path(state["attempt"]))
            all_fits.extend(rows)
            all_stats.append(summary)
            complete = state["returncode"] == 0 and summary["pass"] == summary["planned"]
            if complete:
                write_json(checkpoint, state)
            failed |= not complete or bool(summary["localization_mismatches"])
            write_csv(out / "02_fit_timings.csv", all_fits)
            write_csv(out / "03_method_timing_summary.csv", all_stats)
            write_json(out / "04_execution_summary.json", {
                "session_started_utc": session_start, "updated_utc": now(),
                "session_wall_seconds": time.perf_counter() - start,
                "sum_method_wall_seconds": sum(r["method_wall_seconds"] for r in all_stats),
                "methods_recorded": len(all_stats), "fits_planned": manifest["planned_fits"],
                "fits_passed": sum(r["pass"] for r in all_stats),
                "fits_failed": sum(r["fail"] for r in all_stats),
                "fits_missing_in_attempted_methods": sum(r["missing"] for r in all_stats),
                "localization_mismatches": sum(r["localization_mismatches"] for r in all_stats),
            })
            print(f"{now()} | {method} | {summary['pass']}/{summary['planned']} PASS | "
                  f"{summary['method_wall_seconds']:.2f} s wall", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
