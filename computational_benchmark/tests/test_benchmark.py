import contextlib
import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from common import FIELDS, KEY, MATCH, STAGES, TOTAL, fingerprint, indexed, read_csv, write_csv
from execution import check_checkpoint, elapsed_call, planned_rows, run_case, validate_row
from inventory import verify_identity
from summary import describe, repeated_units


JOB = dict(scenario="within", subject="sub-01", run="run-01", method="LCMV", configuration_key="chosen",
           configuration_sha256=fingerprint({"montage": "32"}), parameter_owner="all", model_subject="sub-01",
           montage="32", archived_status="PASS", archived_localization_distance_mm=20.0,
           archived_channels=2, archived_channel_names='["e1", "e2"]', archived_pair="X1-2")


class ExampleAdapter:
    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.calls = []

    def solver_environment(self, job):
        return contextlib.nullcontext()

    def prepare(self, job):
        self.calls.append("prepare")
        if self.fail_at == "prepare":
            raise ValueError("Missing resource")
        return SimpleNamespace(actual=["e1", "e2"], fwd={"nsource": 10}, pair="X1-2")

    def reconstruct(self, job, inputs):
        self.calls.append("reconstruct")
        if self.fail_at == "reconstruct":
            raise RuntimeError("Solver failed")
        return [0.01, 0.02, 0.03], 4, 0.001

    def evaluate(self, job, inputs, peak):
        self.calls.append("evaluate")
        if self.fail_at == "evaluate":
            raise ValueError("Missing coordinate transform")
        return 20.002


class TimingTests(unittest.TestCase):
    def test_explicit_boundaries_and_no_subtraction(self):
        calls = []
        ticks = iter(range(6))

        def clock():
            t = next(ticks)
            calls.append(t)
            return t

        timings = {}
        for operation, field in zip(("load", "solve", "distance"), STAGES):
            elapsed_call(timings, field, calls.append, operation, clock=clock)
        self.assertEqual(calls, [0, "load", 1, 2, "solve", 3, 4, "distance", 5])
        self.assertEqual(list(timings.values()), [1, 1, 1])

    def test_pass_and_thresholds(self):
        adapter = ExampleAdapter()
        row = run_case(adapter, JOB, {})
        validate_row(row)
        self.assertEqual(adapter.calls, ["prepare", "reconstruct", "evaluate"])
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(row[TOTAL], sum(row[f] for f in STAGES))
        self.assertEqual([row[f] for f in MATCH], [False, True, True, True])

    def test_failures_preserve_only_completed_stages(self):
        for i, failure in enumerate(("prepare", "reconstruct", "evaluate")):
            with self.subTest(failure=failure):
                adapter = ExampleAdapter(fail_at=failure)
                row = run_case(adapter, JOB, {})
                validate_row(row)
                self.assertEqual(row["status"], "FAIL")
                self.assertEqual(row["failure_stage"], STAGES[i])
                self.assertIn("Traceback", row["traceback"])
                self.assertEqual([f for f in STAGES if f in row], list(STAGES[:i]))
                self.assertNotIn(TOTAL, row)

    def test_integrity_failure_prevents_solver_execution(self):
        adapter = ExampleAdapter()
        row = run_case(adapter, dict(JOB, archived_channel_names='["e2", "e1"]'), {})
        self.assertEqual(adapter.calls, ["prepare"])
        self.assertEqual(row["failure_stage"], "input_integrity")
        self.assertIn(STAGES[0], row)

    def test_invalid_total(self):
        row = run_case(ExampleAdapter(), JOB, {})
        row[TOTAL] *= 2
        with self.assertRaisesRegex(ValueError, "sum"):
            validate_row(row)


class CheckpointTests(unittest.TestCase):
    def test_atomic_roundtrip_schema_and_resume(self):
        plan = planned_rows([JOB], 3)
        run_case(ExampleAdapter(), JOB, plan[0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "timings.csv"
            write_csv(path, FIELDS, plan)
            saved = read_csv(path)
            self.assertEqual(tuple(saved[0]), FIELDS)
            checkpoint = check_checkpoint(planned_rows([JOB], 3), saved)
            self.assertEqual([r["status"] for r in checkpoint.values()], ["PASS", "PENDING", "PENDING"])
            self.assertEqual(list(Path(temp).iterdir()), [path])

    def test_duplicate_and_changed_config_rejected(self):
        plan = planned_rows([JOB], 1)
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            indexed(plan + plan, KEY)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "timings.csv"
            write_csv(path, FIELDS, plan)
            saved = read_csv(path)
            saved[0]["configuration_key"] = "changed"
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                check_checkpoint(plan, saved)

    def test_filters_scope_case_and_select_repetition(self):
        runner = importlib.import_module("03_run_benchmark")
        plan = planned_rows([JOB, dict(JOB, scenario="no-warp"), dict(JOB, run="run-02")], 3)
        filters = SimpleNamespace(case=["sub-01", "run-01"], scenario=["within"], method=["LCMV"],
                                  repetition=[2])
        self.assertEqual([(row["scenario"], row["run"], row["repetition"])
                          for row in runner.select_rows(plan, filters)], [("within", "run-01", 2)])

    def test_archived_schedule_configuration_match(self):
        row = dict(configuration_key="a", reference_subject="sub-02", model_subject="fsaverage",
                   configuration_parameters='{"montage": "32"}', status="PASS", channels="32")
        verify_identity(row, dict(row, channels="32.0"))
        with self.assertRaisesRegex(ValueError, "Archive mismatch"):
            verify_identity(row, dict(row, configuration_parameters='{"montage": "64"}'))


class SummaryTests(unittest.TestCase):
    def test_repetitions_reduce_to_one_median_per_run_method(self):
        raw = [dict(JOB, run=run, status="PASS", **{TOTAL: value})
               for run, value in [("run-01", 1), ("run-01", 4), ("run-01", 100),
                                  ("run-02", 5), ("run-02", 10), ("run-02", 20)]]
        raw.append(dict(JOB, run="run-03", status="FAIL", **{STAGES[0]: 2}))
        unit = repeated_units(raw)
        stats = describe(raw, unit, TOTAL)
        self.assertEqual(stats["planned"], 7)
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["valid_timing_observations"], 2)
        self.assertEqual(stats["raw_timing_observations"], 6)
        self.assertEqual(stats["median_seconds"], 7)
        self.assertEqual(stats["iqr_seconds"], 3)
        self.assertEqual(stats["total_accumulated_seconds"], 140)
        self.assertEqual(describe(raw, unit, STAGES[0])["valid_timing_observations"], 1)


if __name__ == "__main__":
    unittest.main()
