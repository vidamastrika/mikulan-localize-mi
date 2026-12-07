"""Check result integrity and report archived-distance reproduction."""
import math
from pathlib import Path
from collections import defaultdict

from common import DISTANCES, KEY, MANIFEST, MATCH, RAW, digest, parser, read_csv, read_json, write_csv, write_json
from execution import check_checkpoint, planned_rows


def audit(out):
    rows = read_csv(out / RAW)
    plan = read_json(out / "execution_plan.json")
    keys = {tuple(k) for k in plan["keys"]}
    expected = [r for r in planned_rows(read_json(out / MANIFEST)["jobs"], plan["repetitions"])
                if tuple(str(r[k]) for k in KEY) in keys]
    if len(expected) != len(keys):
        raise ValueError("Execution plan contains unknown jobs")
    check_checkpoint(expected, rows)
    groups = defaultdict(list)
    for row in rows:
        actual, expected = row["localization_distance_mm"], row["archived_localization_distance_mm"]
        if row["status"] == "PASS" and (not actual or not math.isfinite(float(actual)) or float(actual) < 0):
            raise ValueError("PASS row lacks a valid localization distance")
        if row["status"] == "PASS" and expected:
            delta = float(actual) - float(expected)
            if delta != float(row["distance_delta_mm"]) or abs(delta) != float(row["absolute_distance_delta_mm"]):
                raise ValueError("Distance difference columns are inconsistent")
            if any(row[field] != str(abs(delta) <= threshold) for field, threshold in MATCH.items()):
                raise ValueError("Numerical agreement labels are inconsistent")
        elif any(row[field] for field in (*DISTANCES[2:], *MATCH)):
            raise ValueError("Distance comparison exists without two successful fits")
        groups[row["scenario"], row["method"]].append(row)
    fields = (*KEY, "configuration_key", "archived_status", "status", *DISTANCES, *MATCH,
              "archived_peak_vertex", "peak_vertex", "archived_peak_time_s", "peak_time_s",
              "selected_coordinate_m", "failure_stage", "failure_reason")
    write_csv(out / "06_localization_reproduction_audit.csv", fields, rows)
    summaries = []
    for (scenario, method), group in groups.items():
        paired = [r for r in group if r["absolute_distance_delta_mm"]]
        summaries.append(dict(scenario=scenario, method=method, planned=len(group),
                              pass_count=sum(r["status"] == "PASS" for r in group),
                              fail_count=sum(r["status"] == "FAIL" for r in group),
                              pending_count=sum(r["status"] == "PENDING" for r in group),
                              archived_failures=sum(r["archived_status"] == "FAIL" for r in group),
                              comparable=len(paired), maximum_absolute_delta_mm=max(
                                  (float(r["absolute_distance_delta_mm"]) for r in paired), default=""),
                              **{f"count_{field}": sum(r[field] == "True" for r in paired) for field in MATCH}))
    write_csv(out / "07_localization_reproduction_summary.csv", summaries[0], summaries)
    print(f"Verified {len(rows)} planned rows and {sum(r['status'] == 'PASS' for r in rows)} successful fits")


def verify_original_inputs(out):
    inventory = read_csv(out / "01_input_inventory.csv")
    originals = [r for r in inventory if r["role"] != "benchmark code"]
    changed = [r["path"] for r in originals if digest(Path(r["path"])) != r["sha256"]]
    write_json(out / "original_input_integrity.json", dict(checked=len(originals), changed=changed))
    if changed:
        raise ValueError(f"Original inputs changed: {changed}")
    print(f"Verified {len(originals)} original input hashes after execution")


if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--investigate-script27", action="store_true",
                    help="Run post-pilot BEM and Champagne diagnostics outside the benchmark")
    ap.add_argument("--verify-inputs", action="store_true", help="Rehash the original experiment inputs after execution")
    args = ap.parse_args()
    audit(args.output)
    if args.verify_inputs:
        verify_original_inputs(args.output)
    if args.investigate_script27:
        from history import investigate
        investigate(args.output)
