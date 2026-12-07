"""Aggregate repeated fits by EEG run and method before estimating distributions."""
from collections import defaultdict
import math
import statistics

from common import STAGES, TOTAL, RAW, read_csv, read_json, write_csv, write_json

UNITS = ("scenario", "subject", "run", "method")
TIMINGS = (*STAGES, TOTAL)


def group_rows(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def repeated_units(rows):
    units = []
    for key, group in group_rows(rows, UNITS).items():
        row = dict(zip(UNITS, key))
        for field in (*TIMINGS, "localization_distance_mm"):
            values = [float(r[field]) for r in group if r.get(field) not in ("", None)]
            row[field] = statistics.median(values) if values else ""
        units.append(row)
    return units


def quantile(values, proportion):
    pos = proportion * (len(values) - 1)
    lower, upper = math.floor(pos), math.ceil(pos)
    return values[lower] + (values[upper] - values[lower]) * (pos - lower)


def describe(raw, units, field):
    valid_raw = [float(row[field]) for row in raw if row.get(field) not in ("", None)]
    values = sorted(float(row[field]) for row in units if row.get(field) not in ("", None))
    result = dict(planned=len(raw), successful=sum(r["status"] == "PASS" for r in raw),
                  failed=sum(r["status"] == "FAIL" for r in raw),
                  pending=sum(r["status"] == "PENDING" for r in raw),
                  valid_timing_observations=len(values), raw_timing_observations=len(valid_raw),
                  total_accumulated_seconds=math.fsum(valid_raw))
    if values:
        q1, q3 = quantile(values, .25), quantile(values, .75)
        result.update(mean_seconds=statistics.fmean(values),
                      sd_seconds=statistics.stdev(values) if len(values) > 1 else "",
                      median_seconds=statistics.median(values), q1_seconds=q1, q3_seconds=q3,
                      iqr_seconds=q3-q1, min_seconds=values[0], max_seconds=values[-1])
    return result


STATS = ("planned", "successful", "failed", "pending", "valid_timing_observations", "raw_timing_observations",
         "mean_seconds", "sd_seconds", "median_seconds", "q1_seconds", "q3_seconds", "iqr_seconds",
         "min_seconds", "max_seconds", "total_accumulated_seconds")


def summarize(out):
    raw = read_csv(out / RAW)
    units = repeated_units(raw)
    for filename, groups, stages in (
        ("08_method_timing_summary.csv", ("scenario", "method"), TIMINGS),
        ("09_scenario_timing_summary.csv", ("scenario",), TIMINGS),
        ("10_participant_timing_summary.csv", ("scenario", "subject", "method"), TIMINGS),
        ("11_stage_timing_summary.csv", ("scenario",), TIMINGS),
    ):
        unit_groups = group_rows(units, groups)
        result = [dict(zip(groups, key), timing=stage, **describe(rows, unit_groups[key], stage))
                  for key, rows in group_rows(raw, groups).items() for stage in stages]
        write_csv(out / filename, (*groups, "timing", *STATS), result)
    sessions = read_json(out / "session_wall_times.json")
    by_scenario = {key[0]: describe(group, group_rows(units, ("scenario",))[key], TOTAL)
                   for key, group in group_rows(raw, ("scenario",)).items()}
    result = dict(overall=describe(raw, units, TOTAL), by_scenario=by_scenario, sessions=sessions,
                  total_session_wall_seconds=math.fsum(s["session_wall_seconds"] for s in sessions if s["session_wall_seconds"] is not None),
                  repetition_aggregation="Median within scenario/participant/run/method, then descriptive statistics across units.",
                  timing_observations="Completed stages remain valid when a later stage fails.",
                  total_accumulated_seconds="Sum across all raw available timings including repetitions.")
    write_json(out / "12_execution_summary.json", result)
    return result
