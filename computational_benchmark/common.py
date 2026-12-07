"""Standard-library I/O and benchmark schema. Safe to import before BLAS setup."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCENARIOS = ("within", "no-warp", "fsaverage", "average-seven")
METHODS = ("MNE", "dSPM", "sLORETA", "eLORETA", "Continuous-ECD", "RAP-MUSIC",
           "LCMV", "MxNE", "irMxNE", "Gamma-MAP", "Champagne", "SESAME")
STAGES = ("input_preparation_seconds", "inverse_reconstruction_seconds",
          "localization_evaluation_seconds")
TOTAL = "total_computational_seconds"
THRESHOLDS = dict(zip(("1e_6", "0_01", "0_1", "1"), (1e-6, .01, .1, 1)))
MATCH = {f"localization_matches_{name}_mm": value for name, value in THRESHOLDS.items()}
KEY = ("scenario", "subject", "run", "method", "repetition")
DISTANCES = ("archived_localization_distance_mm", "localization_distance_mm",
             "distance_delta_mm", "absolute_distance_delta_mm")
FIELDS = (*KEY, "configuration_key", "parameter_owner", "model_subject", "montage",
          "n_channels", "n_sources", *STAGES, TOTAL, *DISTANCES, *MATCH, "status",
          "failure_reason", "started_utc", "ended_utc", "archived_status", "configuration_sha256",
          "failure_stage", "traceback", "peak_vertex", "peak_time_s", "selected_coordinate_m",
          "archived_peak_vertex", "archived_peak_time_s")
RAW = "05_run_level_timings.csv"
MANIFEST = "02_scenario_configuration_manifest.json"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                     dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_csv(path, fields, rows):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)
    atomic(path, write)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    atomic(path, lambda stream: json.dump(value, stream, indent=2, allow_nan=False))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def indexed(rows, fields):
    result = {}
    for row in rows:
        key = tuple(str(row[field]) for field in fields)
        if key in result:
            raise ValueError(f"Duplicate key {key}")
        result[key] = row
    return result


def output_directory(value):
    path = Path(value).expanduser().resolve()
    if not path.is_relative_to(HERE / "results"):
        raise argparse.ArgumentTypeError("Choose an output directory inside computational_benchmark/results")
    return path


def parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--output", type=output_directory, default=HERE / "results/full")
    return ap
