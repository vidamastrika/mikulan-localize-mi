"""Stage timing, execution selection, and checkpoint validation."""
import math
import time
import traceback
from datetime import UTC, datetime

from common import KEY, MATCH, STAGES, TOTAL, indexed


def now():
    return datetime.now(UTC).isoformat()


def elapsed_call(row, field, operation, *args, clock=time.perf_counter):
    started = clock()
    value = operation(*args)
    row[field] = clock() - started
    return value


def run_case(adapter, job, row):
    row.update(status="FAIL", started_utc=now())
    stage = STAGES[0]
    try:
        with adapter.solver_environment(job):
            inputs = elapsed_call(row, stage, adapter.prepare, job)
            row.update(n_channels=len(inputs.actual), n_sources=int(inputs.fwd["nsource"]))
            stage = "input_integrity"
            if job["archived_channels"] is not None and row["n_channels"] != job["archived_channels"]:
                raise ValueError("Effective channel count differs from archive")
            if job["archived_channel_names"]:
                import json
                if inputs.actual != json.loads(job["archived_channel_names"]):
                    raise ValueError("Effective channel identities/order differ from archive")
            if job["archived_pair"] and inputs.pair != job["archived_pair"]:
                raise ValueError("Stimulation pair differs from archive")
            stage = STAGES[1]
            peak = elapsed_call(row, stage, adapter.reconstruct, job, inputs)
            stage = STAGES[2]
            distance = elapsed_call(row, stage, adapter.evaluate, job, inputs, peak)
        row[TOTAL] = sum(row[field] for field in STAGES)
        stage = "result_integrity"
        if not math.isfinite(distance) or distance < 0:
            raise ValueError("Invalid distance")
        position, vertex, stamp = peak
        row.update(localization_distance_mm=distance, peak_vertex=vertex, peak_time_s=stamp,
                   selected_coordinate_m=" ".join(str(x) for x in position))
        archived = job["archived_localization_distance_mm"]
        if archived is not None:
            delta = distance - archived
            row.update(distance_delta_mm=delta, absolute_distance_delta_mm=abs(delta))
            row.update({field: abs(delta) <= tolerance for field, tolerance in MATCH.items()})
        row["status"] = "PASS"
    except Exception as exc:
        row.update(failure_reason=f"{type(exc).__name__}: {exc}",
                   failure_stage=stage, traceback=traceback.format_exc())
    finally:
        row["ended_utc"] = now()
    return row


def planned_rows(jobs, repetitions):
    return [dict(job, repetition=rep, status="PENDING")
            for rep in range(1, repetitions + 1) for job in jobs]


def check_checkpoint(planned, saved):
    expected, actual = indexed(planned, KEY), indexed(saved, KEY)
    if list(expected) != list(actual):
        raise ValueError("Checkpoint job keys/order differ from the frozen plan")
    for key, row in actual.items():
        for field in ("configuration_key", "configuration_sha256", "parameter_owner", "model_subject",
                      "montage", "archived_status"):
            if row[field] != str(expected[key][field]):
                raise ValueError(f"Checkpoint configuration mismatch for {key}, {field}")
        archived = expected[key]["archived_localization_distance_mm"]
        if row["archived_localization_distance_mm"] != ("" if archived is None else str(archived)):
            raise ValueError(f"Checkpoint archive distance mismatch for {key}")
        validate_row(row)
    return actual


def validate_row(row):
    status = row["status"]
    if status not in ("PASS", "FAIL", "PENDING"):
        raise ValueError(f"Unknown status {status}")
    values = [float(row[field]) if row.get(field) not in (None, "") else None for field in (*STAGES, TOTAL)]
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in values):
        raise ValueError("Invalid stage timing")
    if (status == "PENDING" and any(v is not None for v in values)
            or status == "PASS" and (any(v is None for v in values)
                                     or not row.get("started_utc") or not row.get("ended_utc"))):
        raise ValueError("Status does not match execution fields")
    completed = sum(v is not None for v in values[:3])
    if any(v is None for v in values[:completed]) or (values[3] is not None) != (completed == 3):
        raise ValueError("Incomplete or out-of-order timing stages")
    if completed == 3 and not math.isclose(values[3], sum(values[:3]), rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Total must equal sum of stages")
    if status == "FAIL" and not all(row.get(k) for k in ("failure_stage", "failure_reason", "traceback")):
        raise ValueError("Failed job lacks diagnostics")
