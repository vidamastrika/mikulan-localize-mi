"""Resolve the final manuscript archives and build an immutable job inventory."""
import collections
import itertools
import math

from common import (HERE, METHODS, ROOT, SCENARIOS, digest, fingerprint, indexed,
                    read_csv, read_json, write_csv, write_json, MANIFEST)

OUT = ROOT / "outputs"
WITHIN = OUT / "26_twelve_methods_comparison"
NOW = ROOT / "cross_subject_no_warp"
FS = ROOT / "cross_subject_fsaverage/template_montage_no_digitization"
AVG = ROOT / "localize_mi_average_seven"
FSOUT = FS / "outputs"
AVGOUT = AVG / "outputs"
FROZEN = NOW / "source/03_solver_code"
RECON = {
    "fsaverage": FSOUT / "03_reconstruct_assumed_v1",
    "average-seven": AVGOUT / "03_maskface_reconstruct_no_digitization",
}
FORWARD = {
    "fsaverage": FSOUT / "02_template_forward_assumed_v1",
    "average-seven": AVGOUT / "02_maskface_forward_no_digitization",
}
CASE_FIELDS = ("test_subject", "run", "method")
INPUT_FIELDS = ("role", "path", "size_bytes", "sha256")
COVARIANCE = (-.250, -.050)
TARGET = (-.002, .002)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative_or_absolute(raw):
    """Allow the archived repository root to move, keeping external paths explicit."""
    from pathlib import Path
    p = Path(raw)
    if p.is_absolute() and ROOT.name in p.parts:
        return ROOT.joinpath(*p.parts[p.parts.index(ROOT.name) + 1:])
    return p if p.is_absolute() else ROOT / p


def eeg_paths(dataset, subject, run):
    folder = dataset / "derivatives/epochs" / subject / "eeg"
    stem = f"{subject}_task-seegstim_{run}"
    return {suffix: folder / f"{stem}_{suffix}" for suffix in
            ("epochs.npy", "channels.tsv", "epochs.tsv", "epochs.json")}


def forward_path(dataset, subject):
    return dataset / "derivatives/sourcemodelling" / subject / "fwd" / f"{subject}_fwd.fif"


def truth_paths(dataset, subject):
    return (dataset / "derivatives/epochs" / subject / "ieeg" /
            f"{subject}_task-seegstim_space-surface_electrodes.tsv",
            dataset / "derivatives/sourcemodelling" / subject / "xfm" /
            f"{subject}_from-head_to-surface.h5")


def bem_path(subject):
    return OUT / "12_additional_methods_all_runs/bem" / f"{subject}-bem-sol.fif"


def resolve(dataset, output):
    require(not (output / "execution_plan.json").exists(),
            "An execution plan already exists; audit a fresh output or resume the existing plan")
    files = {}

    def track(path, role, expected=None):
        path = path.absolute()
        key = str(path)
        if key not in files:
            files[key] = dict(role=role, path=key, size_bytes=path.stat().st_size, sha256=digest(path))
        if expected is not None:
            require(files[key]["sha256"] == expected, f"Archived hash differs for {path}")
        return path

    def records(path):
        return read_csv(track(path, "archived result or frozen schedule"))

    def manifest(path):
        return read_json(track(path, "archived manifest"))

    selected = indexed(records(WITHIN / "complete_all_pass/tables/01_selected_configuration_definitions.csv"),
                       ("method",))
    require(set(selected) == {(method,) for method in METHODS}, "Within selection methods differ")
    rerun = indexed(records(OUT / "27_within_subject_runtime/02_fit_timings.csv"),
                    ("subject", "run", "method"))
    within_manifest = manifest(OUT / "27_within_subject_runtime/01_manifest.json")
    for raw, expected in within_manifest["input_sha256"].items():
        track(relative_or_absolute(raw), "Script 27 original input", expected)
    for path in (ROOT / "src/localize_mi").glob("*.py"):
        track(path, "within numerical policy")
    for name in ("11_additional_method_pilot", "19_next_method_pilot",
                 "26_compare_twelve_methods"):
        track(ROOT / "scripts" / f"{name}.py", "within numerical or selection policy")
    within_bems = {}
    within = []
    for row in records(WITHIN / "all_methods_all_pass_configurations.csv"):
        pick = selected[(row["method"],)]
        if row["configuration_key"] != pick["configuration_key"]:
            continue
        require(read_params(row) == read_params(pick), "Within archive configuration differs")
        key = (row["subject"], row["run"], row["method"])
        require(rerun[key]["configuration_key"] == row["configuration_key"], f"Script 27 key differs {key}")
        if row["method"] == "Continuous-ECD":
            subject = row["subject"]
            archived_bem = track(relative_or_absolute(row["bem_file"]), "within original archived ECD BEM")
            resource = track(bem_path(subject), "byte-identical prepared individual BEM")
            require(files[str(archived_bem)]["sha256"] == files[str(resource)]["sha256"],
                    f"Within BEM copy differs from archived BEM for {subject}")
            within_bems[subject] = str(archived_bem)
        row.update(test_subject=row["subject"], parameter_owner="all seven (in-sample)",
                   model_subject=row["subject"], montage_template_subject="sub-01")
        within.append(make_job("within", row, "localization_distance_mm"))
    require(len(rerun) == len(within) == 732, "Within archive coverage differs")

    no_warp = []
    loc = NOW / "outputs/06_evaluate_localization"
    final = NOW / "outputs/03_reference_based_final/01_execution_status.csv"
    conditions = ("test_subject", "run", "method", "condition")
    frozen = indexed(records(final), conditions)
    resolved = manifest(NOW / "outputs/03_reference_based/05_resolved_configurations.json")
    for row in records(loc / "03_primary_localization.csv"):
        if (row["strategy"], row["condition"]) != ("LOSO", "single_reference_no_warp"):
            continue
        ref = row["reference_subject"]
        require(ref != row["test_subject"] and row["model_subject"] == ref, "No-warp fold/model differs")
        row["parameter_owner"] = row["test_subject"]
        if not row["montage_template_subject"]:
            require(row["status"] == "FAIL", "Successful no-warp job lacks a montage reference")
            row["montage_template_subject"] = ref
        require(row["montage_template_subject"] == ref, "Selected no-warp montage reference differs")
        if row.get("bem_sha256"):
            track(bem_path(ref), "no-warp original ECD BEM", row["bem_sha256"])
        check = frozen[tuple(row[k] for k in conditions)]
        verify_identity(row, check)
        config = resolved[f"{row['method']}|{row['test_subject']}"]
        require(row["configuration_key"] == config["configuration_key"] and read_params(row) == config["parameters"], "No-warp resolved configuration differs")
        no_warp.append(make_job("no-warp", row, "raw_head_separation_mm"))
    for path in FROZEN.rglob("*.py"):
        track(path, "no-warp frozen numerical policy")
    no_warp_manifest = manifest(NOW / "outputs/03_reference_based/06_frozen_run_manifest.json")
    track(NOW / "scripts/03_run_localization_before_patch.py", "original no-warp reconstruction",
          no_warp_manifest["script_sha256"])
    track(NOW / "scripts/03_run_localization.py", "patched no-warp numerical dispatch")

    track(FSOUT / "04_evaluate_diagnostics/02_ground_truth_diagnostic_reference.csv", "template ground-truth HEAD reference")
    templates = {}
    template_metadata = {}
    for scenario, archive, distance in (
        ("fsaverage", FSOUT / "04_evaluate_diagnostics/01_run_level_diagnostics.csv", "diagnostic_distance_mm"),
        ("average-seven", AVGOUT / "13_fixed_hydrocel_compare/02_maskface_fit_diagnostics.csv", "distance_mm"),
    ):
        recon, anatomy = RECON[scenario], FORWARD[scenario]
        model = manifest(anatomy / "01_forward_manifest.json")
        prep_path = next(p for p in model["input_sha256"] if p.endswith("/01_experiment_manifest.json"))
        prep = manifest(relative_or_absolute(prep_path))
        resources = {r["role"]: r["path"] for r in prep["fsaverage_resources"]}
        fwd = track(relative_or_absolute(model["forward_path"]), "prepared template forward",
                    model["forward_sha256"])
        bem_raw = model.get("bem_solution", resources["bem_solution"])
        bem = track(relative_or_absolute(bem_raw), "prepared template BEM", model["input_sha256"][bem_raw])
        for raw, expected in model["input_sha256"].items():
            track(relative_or_absolute(raw), "template construction or frozen policy input", expected)
        snapshots = recon / "source_snapshots"
        for path in snapshots.iterdir():
            if path.is_file():
                track(path, "template reconstruction source snapshot")
        subsets = next(x["copy_path"] for x in prep["source_inventory"]
                       if x["copy_path"].endswith("/01_montage/fsaverage_geometry/fsaverage-trans.fif"))
        subsets = track(relative_or_absolute(subsets).parents[1] / "template_nominal_subsets.json",
                        "frozen template montage subsets")
        coordinates = track(anatomy / "04_template_sensor_coordinates.csv", "template HEAD electrode coordinates")
        execution = indexed((r for r in records(recon / "01_execution_status.csv") if r["strategy"] == "LOSO"),
                            CASE_FIELDS)
        schedule = indexed((r for r in records(recon / "02_reconstruction_plan.csv") if r["strategy"] == "LOSO"),
                           CASE_FIELDS)
        configs_path = recon / "05_resolved_configurations.json"
        if not configs_path.is_file():
            configs_path = relative_or_absolute(next(x["copy_path"] for x in prep["source_inventory"]
                                                     if x["copy_path"].endswith("/resolved_configurations.json")))
        configs = manifest(configs_path)
        jobs = []
        for row in records(archive):
            if row["strategy"] != "LOSO":
                continue
            key = tuple(row[k] for k in CASE_FIELDS)
            verify_identity(row, execution[key])
            verify_identity(row, schedule[key], status=False)
            owner = row["test_subject"]
            cfg = configs[f"LOSO|{row['method']}|{owner}"]
            require(row["parameter_owner"] == owner and cfg["configuration_key"] == row["configuration_key"]
                    and cfg["parameters"] == read_params(row), f"Template LOSO parameter owner/config differs {key}")
            jobs.append(make_job(scenario, row, distance))
        require(len(jobs) == len(schedule) == len(execution), f"Incomplete {scenario} archive")
        templates[scenario] = jobs
        template_metadata[scenario] = dict(forward=str(fwd), bem=str(bem), subsets=str(subsets),
                                           coordinates=str(coordinates), snapshots=str(snapshots),
                                           forward_manifest=model)

    all_jobs = dict(zip(SCENARIOS, (within, no_warp, *templates.values())))
    discovered = {(p.parent.parent.name, p.name.split("_")[2])
                  for p in dataset.glob("derivatives/epochs/sub-*/eeg/*_task-seegstim_run-*_epochs.npy")}
    counts = collections.Counter(subject for subject, _ in discovered)
    require(sorted(counts.values()) == [6, 7, 7, 7, 9, 11, 14] and len(discovered) == 61,
            f"Dataset run counts differ: {counts}")
    expected = {(s, r, m) for (s, r), m in itertools.product(discovered, METHODS)}
    for scenario, jobs in all_jobs.items():
        require(set(indexed(jobs, ("subject", "run", "method"))) == expected,
                f"{scenario}: expected 61 runs for every method")
    for subject, run in sorted(discovered):
        for path in eeg_paths(dataset, subject, run).values():
            track(path, "released preprocessed EEG")
        for path in truth_paths(dataset, subject):
            track(path, "reference coordinates or transform")
        track(forward_path(dataset, subject), "released individual forward with embedded source spaces")
        track(bem_path(subject), "prepared existing individual BEM")
        track(dataset / "derivatives/epochs" / subject / "eeg" /
              f"{subject}_task-seegstim_coordsystem.json", "individual EEG coordinate metadata")
    for scenario in RECON:
        inv = RECON[scenario] / "08_eeg_input_inventory.csv"
        archived_eeg = records(inv)
        for row in archived_eeg:
            old = relative_or_absolute(row["path"])
            actual = eeg_paths(dataset, row["test_subject"], row["run"])
            matching = [p for p in actual.values() if p.name == old.name]
            require(len(matching) == 1, f"Unrecognized archived EEG path {old}")
            track(matching[0], "released preprocessed EEG", row["sha256"])
    setup_artifacts = {
        "template_manifest": AVG / "maskface_template/outputs/03_template/run_05/manifest.json",
        "template_log": AVG / "maskface_template/outputs/03_template/run_05/construction.log",
        "anatomy_manifest": AVG / "maskface_template/outputs/05_freesurfer/run_07/manifest.json",
        "reconstruction_log": AVG / "maskface_template/outputs/05_freesurfer/run_07/recon-all.log",
    }
    for path in setup_artifacts.values():
        track(path, "historical timing provenance")
    for path in HERE.glob("*.py"):
        track(path, "benchmark code")
    jobs = [job for s in SCENARIOS for job in sorted(all_jobs[s],
            key=lambda j: (j["subject"], j["run"], METHODS.index(j["method"])))]
    data = dict(dataset=str(dataset), counts=dict(sorted(counts.items())), templates=template_metadata,
                jobs=jobs, within_original_bems=within_bems,
                setup_artifacts={role: str(path) for role, path in setup_artifacts.items()},
                input_inventory_sha256=fingerprint(list(files.values())),
                common_preprocessing=dict(noise_covariance="auto", noise_window_s=COVARIANCE,
                                          target_window_s=TARGET, reference="average across all good channels"),
                scenario_policies={
                    "within": dict(parameter_selection="Script 26 complete all-pass, all runs",
                                   montage_coordinates="released individual forward, sub-01 nominal subsets",
                                   metric="Euclidean distance in participant surface/MRI coordinates"),
                    "no-warp": dict(parameter_selection="held-out participant LOSO, reference subject anatomy",
                                    montage_coordinates="reference forward and its nominal subsets",
                                    metric="Euclidean separation between unregistered native HEAD frames"),
                    "fsaverage": dict(parameter_selection="frozen held-out participant LOSO",
                                      montage_coordinates="fixed GSN-HydroCel-256, no digitization",
                                      metric="Euclidean separation between unregistered native HEAD frames"),
                    "average-seven": dict(parameter_selection="final Maskface manuscript LOSO, held-out parameter selection",
                                          montage_coordinates="fixed GSN-HydroCel-256, no digitization",
                                          metric="Euclidean separation between unregistered native HEAD frames")},
                peak_policy="Maximum absolute cortical peak in the known hemisphere; SESAME posterior peak; maximum GOF for dipoles",
                execution_order="repetition, scenario, participant, run, method")
    write_csv(output / "01_input_inventory.csv", INPUT_FIELDS, files.values())
    write_json(output / MANIFEST, data)
    return data


def read_params(row):
    import json
    return json.loads(row["configuration_parameters"])


def verify_identity(row, other, status=True):
    keys = ("configuration_key", "reference_subject", "model_subject")
    if status:
        keys += ("status",)
        require(float(row["channels"] or "0") == float(other["channels"] or "0"), "Archived channel count differs")
    require(all(row.get(k) == other.get(k) for k in keys) and read_params(row) == read_params(other),
            f"Archive mismatch: {tuple(row.get(k) for k in CASE_FIELDS)}")


def make_job(scenario, row, distance_field):
    params = read_params(row)
    for key, value in zip(("covariance_tmin_s", "covariance_tmax_s", "target_tmin_s", "target_tmax_s"),
                          (*COVARIANCE, *TARGET)):
        require(float(params.get(key, row.get(key) or value)) == value, f"Unexpected {key}: {row}")
    require(row["status"] in ("PASS", "FAIL"), "Archive has unresolved job")
    distance = float(row[distance_field]) if row["status"] == "PASS" else None
    require(distance is None or math.isfinite(distance), "Archive distance is non-finite")
    peak_time = row.get("peak_time_s", "")
    if scenario == "within":
        peak_ms = row.get("selected_time_ms") or row.get("peak_time_ms")
        if peak_ms:
            peak_time = float(peak_ms) / 1000
    return dict(scenario=scenario, subject=row["test_subject"], run=row["run"], method=row["method"],
                configuration_key=row["configuration_key"], parameters=params, configuration_sha256=fingerprint(params),
                parameter_owner=row["parameter_owner"], model_subject=row["model_subject"],
                montage=params["montage"], montage_template_subject=row["montage_template_subject"],
                archived_status=row["status"], archived_localization_distance_mm=distance,
                archived_channels=int(float(row["channels"])) if row["channels"] else None,
                archived_channel_names=row.get("actual_channels_json", ""),
                archived_peak_vertex=row.get("peak_vertex", ""),
                archived_peak_time_s=peak_time, archived_failure=row.get("failure_reason", ""),
                archived_pair=row.get("stimulation_pair", ""), archived_bem_sha256=row.get("bem_sha256", ""))
