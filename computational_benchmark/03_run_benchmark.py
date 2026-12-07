"""Run the frozen benchmark serially and checkpoint after every attempted fit."""
import time

SESSION_STARTED = time.perf_counter()

import contextlib
import fcntl
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

from common import (FIELDS, KEY, MANIFEST, METHODS, RAW, ROOT, SCENARIOS, TOTAL, digest, fingerprint,
                    indexed, parser, read_csv, read_json, write_csv, write_json)
from execution import check_checkpoint, now, planned_rows, run_case, validate_row

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS", "NUMBA_NUM_THREADS")


def positive(value):
    n = int(value)
    if n < 1:
        raise ValueError("Expected a positive integer")
    return n


def environment(threads):
    for name in THREAD_VARS:
        os.environ[name] = str(threads)
    os.environ.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", MNE_DONTWRITE_HOME="true")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mikulan-computational-benchmark-mpl")
    cpu = json.loads(subprocess.check_output(["lscpu", "-J"], text=True))["lscpu"]
    topology = {r["field"].rstrip(":"): r["data"] for r in cpu
                if r["field"] in ("Architecture:", "Model name:", "Socket(s):", "Core(s) per socket:",
                                  "Thread(s) per core:", "CPU(s):", "NUMA node(s):")}
    physical = int(topology["Socket(s)"]) * int(topology["Core(s) per socket"])
    branches = {}
    for branch in ("HEAD", "modern-mne-pipeline", "experiment/loso-single-reference-no-warp",
                   "experiment/loso-single-reference-fsaverage", "experiment/localize-mi-average-seven"):
        branches[branch] = subprocess.check_output(["git", "rev-parse", branch], cwd=ROOT, text=True).strip()
    packages = ("mne", "numpy", "scipy", "pandas", "scikit-learn", "sesameeg", "invertmeeg",
                "h5py", "joblib", "threadpoolctl", "matplotlib", "nibabel")
    return dict(cpu=topology, physical_cpus=physical, logical_cpus=os.cpu_count(),
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                ram_bytes=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
                operating_system=platform.platform(), python=sys.version, python_executable=sys.executable,
                versions={pkg: importlib.metadata.version(pkg) for pkg in packages}, git=branches,
                threads=threads, requested_thread_environment={k: os.environ[k] for k in (*THREAD_VARS, "OMP_DYNAMIC", "MKL_DYNAMIC")},
                mne_joblib_policy="Original calls use serial n_jobs=None; MNE_FORCE_SERIAL=true",
                random_seeds={"MxNE": 0, "irMxNE": 0, "SESAME": 0,
                              "other_methods": "No explicit solver seed in the original configurations"},
                file_cache="Uncontrolled operating-system cache. Inputs and solvers rebuilt for each job.",
                session_wall_boundary="From Python entry point before imports and audits to session close; interpreter startup excluded")


def select_rows(plan, args):
    return [row for row in plan if
            (not args.case or [row["subject"], row["run"]] == args.case)
            and (not args.scenario or row["scenario"] in args.scenario)
            and (not args.method or row["method"] in args.method)
            and (not args.repetition or row["repetition"] in args.repetition)]


def main():
    sys.dont_write_bytecode = True
    start_utc = now()
    ap = parser(__doc__)
    ap.add_argument("--threads", type=positive, default=1)
    ap.add_argument("--repetitions", type=positive, default=1)
    ap.add_argument("--repetition", type=positive, action="append", help="Execute only this repetition (repeatable)")
    ap.add_argument("--case", nargs=2, metavar=("SUBJECT", "RUN"))
    ap.add_argument("--scenario", choices=SCENARIOS, action="append")
    ap.add_argument("--method", choices=METHODS, action="append")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    out = args.output.resolve()
    manifest = read_json(out / MANIFEST)
    plan = planned_rows(manifest["jobs"], args.repetitions)
    requested = select_rows(plan, args)
    if not requested or any(r > args.repetitions for r in args.repetition or []):
        ap.error("Filters or repetition selection are outside the frozen plan")
    print(f"Plan contains {len(plan)} jobs. Selected {len(requested)} jobs.", flush=True)
    if args.dry_run:
        return 0
    # A case/filter on a fresh output scopes that output's plan. A resume filter
    # only narrows the set of already-planned PENDING jobs.
    env = environment(args.threads)
    os.environ["MNE_FORCE_SERIAL"] = "true"
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = out / RAW
        signature_path = out / "execution_plan.json"
        env_path = out / "04_software_hardware_environment.json"
        sessions_path = out / "session_wall_times.json"
        signature = dict(manifest_sha256=digest(out / MANIFEST), repetitions=args.repetitions,
                         environment_sha256=fingerprint(env))
        if args.resume:
            saved_plan = read_json(signature_path)
            keys = {tuple(key) for key in saved_plan.pop("keys")}
            if signature != saved_plan:
                raise ValueError("Resume requires identical audited inputs, repetitions, and environment")
            plan = [row for row in plan if tuple(str(row[k]) for k in KEY) in keys]
            requested = select_rows(plan, args)
            if not requested:
                raise ValueError("Resume filters match no planned job")
        elif signature_path.exists() or raw.exists():
            raise FileExistsError("Output already contains an execution plan. Use --resume or a fresh output.")
        else:
            # Keep all repetitions in the checkpoint, even when only a subset is requested.
            scope = SimpleNamespace(case=args.case, method=args.method, scenario=args.scenario, repetition=None)
            plan = select_rows(plan, scope)
        inventory = read_csv(out / "01_input_inventory.csv")
        normalized = [{**r, "size_bytes": int(r["size_bytes"])} for r in inventory]
        if fingerprint(normalized) != manifest["input_inventory_sha256"]:
            raise ValueError("Inventory does not match the audited plan")
        for file in inventory:
            if digest(Path(file["path"])) != file["sha256"]:
                raise ValueError(f"Audited input changed: {file['path']}")
        from adapters import Adapters
        import mne
        from threadpoolctl import threadpool_info, threadpool_limits
        mne.set_log_level("ERROR")
        warnings.filterwarnings("ignore")
        jobs = indexed(plan, KEY)
        records = check_checkpoint(plan, read_csv(raw)) if raw.is_file() else indexed(
            [{field: row.get(field, "") for field in FIELDS} for row in plan], KEY)
        with threadpool_limits(limits=args.threads):
            env["effective_threadpools"] = threadpool_info()
            if any(pool["num_threads"] != args.threads for pool in env["effective_threadpools"]):
                raise RuntimeError("Effective thread pools differ from the requested limit")
            with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
                adapter = Adapters(manifest)
                env["effective_threadpools_after_adapter_import"] = threadpool_info()
            if any(pool["num_threads"] != args.threads for pool in env["effective_threadpools_after_adapter_import"]):
                raise RuntimeError("Adapter thread pools differ from the requested limit")
            if not args.resume:
                write_json(env_path, env)
                write_json(signature_path, dict(signature, keys=list(jobs)))
                write_csv(raw, FIELDS, records.values())
            sessions = read_json(sessions_path) if sessions_path.is_file() else []
            session = dict(started_utc=start_utc, ended_utc=None, session_wall_seconds=None, attempted=0)
            sessions.append(session)
            write_json(sessions_path, sessions)
            try:
                for request in requested:
                    key = tuple(str(request[k]) for k in KEY)
                    row = records[key]
                    if row["status"] != "PENDING":
                        continue
                    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
                        run_case(adapter, jobs[key], row)
                    validate_row(row)
                    write_csv(raw, FIELDS, records.values())
                    session["attempted"] += 1
                    print(f"{' '.join(key)} {row['status']} {row.get(TOTAL, '')} {row['failure_reason']}",
                          flush=True)
            finally:
                session.update(ended_utc=now(), session_wall_seconds=time.perf_counter() - SESSION_STARTED)
                write_json(sessions_path, sessions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
