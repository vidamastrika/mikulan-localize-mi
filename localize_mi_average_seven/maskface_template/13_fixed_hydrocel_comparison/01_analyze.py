#!/usr/bin/env python3
"""Audit and compare completed fixed-HydroCel-256 template reconstructions."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MASK = HERE.parents[1] / "outputs"
REPO = MASK.parents[1]
FS = REPO / "cross_subject_fsaverage/template_montage_no_digitization"
POOL = "Pooled-all-subjects"
LABELS = {"LOSO": "LOSO", "Single-reference": "Single Reference",
          POOL: "All-Seven pooled (in-sample)"}
KEY = ["test_subject", "run", "method"]
PAIR = KEY + ["strategy", "reference_subject"]
MODELS = ["fsaverage", "Maskface Average-Seven"]
COUNTS = {"LOSO": 732, "Single-reference": 4392, POOL: 732}
SHARED_INPUTS = {
    "04_template_sensor_coordinates.csv", "template_nominal_subsets.json",
    "resolved_configurations.json", "03_run_localization.py", "09_full_parameter_grid.py",
    "19_next_method_pilot.py", "io.py", "inverse.py", "sesame_capacity_compat.py",
}
SHARED_FIELDS = [
    "channels", "actual_channels_json", "nominal_channels_json", "replacement_details_json",
    "original_bad_channels_json", "reference_channel_scope", "eeg_data_sha256",
    "epoch_times_sha256", "sampling_frequency_hz", "highpass_hz", "lowpass_hz",
    "baseline_json", "montage_template_subject", "n_epochs", "covariance_method_selected",
    "stimulation_pair", "hemisphere", "selection_criterion", "hemisphere_constraint_applied",
]
LIMITATIONS = [
    "Average-Seven contains MRI contributions from all seven participants.",
    "LOSO holds out the test participant from inverse parameter selection only. Its MRI remains in the anatomical template.",
    "All-Seven pooled parameter selection is in-sample.",
    "HydroCel-to-Localize-MI channel correspondence remains ASSUMED_UNVERIFIED.",
    "Maskface anatomical approval remains pending.",
    "Unregistered HEAD-coordinate distances are diagnostics in millimetres. Anatomical localization errors have not been validated.",
]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


policy = load(FS / "scripts/12_compare_parameter_strategies.py")
require = policy.require


def json_read(path):
    return json.loads(path.read_text())


def frozen_inputs(manifest):
    names = {}
    for path, checksum in manifest["input_sha256"].items():
        name = Path(path).name
        if name in SHARED_INPUTS or "/derivatives/epochs/" in path:
            require(names.get(name, checksum) == checksum, f"Conflicting frozen input {name}")
            names[name] = checksum
    require(SHARED_INPUTS <= names.keys() and len(names) == len(SHARED_INPUTS) + 244,
            "Frozen policy or EEG inputs missing")
    return names


def audit_forward(path, read):
    import mne

    manifest = json_read(read(path))
    require(manifest["status"] == "PASS_EXPLORATORY_FORWARD_NUMERICAL_ONLY"
            and manifest["phase"] == "build", f"Invalid forward status in {path}")
    rules = manifest["policy"]
    require(rules["mapping"] == "ASSUMED_UNVERIFIED" and not rules["individual_geometry_used"],
            f"Unexpected geometry policy in {path}")
    forward_path = Path(manifest["forward_path"])
    read(forward_path)
    require(policy.digest(forward_path) == manifest["forward_sha256"], "Forward digest mismatch")
    for filename, checksum in manifest["input_sha256"].items():
        require(policy.digest(read(Path(filename))) == checksum, f"Forward input changed: {filename}")
    coords = pd.read_csv(path.parent / "04_template_sensor_coordinates.csv")
    forward = mne.read_forward_solution(forward_path, verbose=False)
    xyz = coords[[f"template_head_{a}_m" for a in "xyz"]].to_numpy()
    require(coords.dataset_channel.tolist() == [f"e{i}" for i in range(1, 257)]
            and forward["info"]["ch_names"] == coords.dataset_channel.tolist()
            and np.allclose([ch["loc"][:3] for ch in forward["info"]["chs"]], xyz, rtol=0, atol=1e-7)
            and forward["nsource"] == manifest["n_sources"]
            and np.isfinite(forward["sol"]["data"]).all(), f"Invalid forward geometry in {path}")
    return manifest, xyz


def audit_ledger(root, model, manifest_path, forward, configs, pooled, refs, read):
    path = root / "01_execution_status.csv"
    frame = pd.read_csv(read(path), low_memory=False, keep_default_na=False, na_values=[""])
    manifest = json_read(read(root / "06_frozen_run_manifest.json"))
    hashes = manifest["input_sha256"]
    require(hashes[str(manifest_path)] == policy.digest(manifest_path)
            and hashes[forward["forward_path"]] == forward["forward_sha256"]
            and not manifest["individual_geometry_used"], f"Forward provenance differs in {root}")
    wrapper = FS / "scripts/03_reconstruct.py"
    archived = root / "source_snapshots/03_reconstruct.py.txt"
    wrapper_path = archived if archived.exists() else wrapper
    actual_wrapper = policy.digest(read(wrapper_path))
    expected_wrapper = hashes[str(wrapper)]
    relocation = root / "10_relocation_provenance.json"
    if relocation.exists():
        move = json_read(read(relocation))
        require(actual_wrapper == move["original_reconstruction_script_sha256"]
                and expected_wrapper == move["relocated_reconstruction_script_sha256"],
                "Archived Maskface wrapper does not match relocation provenance")
        require(policy.digest(read(wrapper)) == expected_wrapper, "Relocated wrapper digest differs")
    else:
        require(actual_wrapper == expected_wrapper, f"Reconstruction wrapper digest differs in {root}")
    require(frame.model_subject.eq(model).all() and frame.status.isin(["PASS", "FAIL"]).all(),
            f"Expected a terminal {model} ledger")
    is_pooled = "assessment" in frame
    if is_pooled:
        require(frame.assessment.eq("in_sample").all(), "Expected pooled in-sample ledger")
        frame["reference_subject"] = ""
    else:
        require(frame.forward_sha256.eq(forward["forward_sha256"]).all()
                and frame.mapping_status.eq("ASSUMED_UNVERIFIED").all(), "Row provenance differs")
    counts = {POOL: 732} if is_pooled else {k: COUNTS[k] for k in ("LOSO", "Single-reference")}
    require(frame.groupby("strategy").size().to_dict() == counts
            and not frame.duplicated(PAIR).any(), f"Unexpected schedule in {root}")
    subjects = set(refs.test_subject)
    runs = set(zip(refs.test_subject, refs.run))
    for strategy, subset in frame.groupby("strategy"):
        require(set(map(tuple, subset[KEY].to_numpy())) ==
                {(s, r, m) for s, r in runs for m in policy.METHODS}
                and subset.groupby(KEY).size().eq(6 if strategy == "Single-reference" else 1).all(),
                f"Unexpected run coverage for {strategy}")
        for row in subset.itertuples():
            if strategy == POOL:
                config = pooled[row.method]
            else:
                owner = row.test_subject
                if strategy == "Single-reference":
                    owner = row.reference_subject
                    require(owner in subjects - {row.test_subject}, "Invalid Single Reference owner")
                require(row.parameter_owner == owner, "Invalid parameter owner")
                config = configs[f"{strategy}|{row.method}|{owner}"]
            require(row.configuration_key == config["configuration_key"]
                    and json.loads(row.configuration_parameters) == config["parameters"],
                    f"Frozen selection differs for {row.test_subject} {row.run} {row.method}")
    counts_file = pd.read_csv(read(root / "07_execution_summary.csv"))
    keys = [c for c in ["strategy", "method", "status"] if c in counts_file]
    require(frame.groupby(keys).size().equals(counts_file.set_index(keys)["count"].sort_index()),
            f"Execution summary differs in {root}")
    for axis in "xyz":
        column = f"estimated_head_{axis}_mm"
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return policy.distances(frame, refs), manifest


def run_units(frame, distance):
    keys = ["strategy", *KEY]
    grouped = frame.groupby(keys)[distance]
    return grouped.median().where(grouped.count().eq(
        grouped.size())).rename(distance).reset_index()


def statistics(frame, groups, distance):
    rows = []
    for keys, group in frame.groupby(groups, sort=False):
        values = group[distance].dropna()
        stats = policy.summary(values)
        rows.append(dict(zip(groups, keys, strict=True), **stats,
                         iqr_mm=stats["q75_mm"] - stats["q25_mm"]))
    return pd.DataFrame(rows)


def plot(out, mask_runs, paired_runs, participant):
    import matplotlib.pyplot as plt

    style = load(FS / "scripts/07_style_figures_like_no_warp.py")
    master = load(HERE.parent / "10_pooled_no_digitization/03_master_figure.py")
    metadata, methods, families = style.no_warp_metadata(
        REPO / "cross_subject_no_warp/scripts/09_visualize_results.py")
    wide = mask_runs.pivot(index=KEY, columns="strategy", values="distance_mm").dropna().reset_index()
    master.render_master(
        wide, list(LABELS.values()), metadata, methods, families, style, out,
        "maskface_strategies", "strategy", "Maskface Average-Seven · Fixed HydroCel-256",
        f"{len(wide)} common run–method units · Single Reference uses the median of six successful fits",
    )
    colors = plt.get_cmap("tab20")([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 5])
    for number, strategy in enumerate(LABELS.values(), 1):
        data = paired_runs[paired_runs.strategy.eq(strategy)]
        fig, axes = plt.subplots(3, 4, figsize=(13, 9), sharey=True, layout="constrained")
        for ax, method, color in zip(axes.flat, methods, colors, strict=True):
            values = data[data.method.eq(method)][MODELS].dropna()
            boxes = ax.boxplot([values[m] for m in MODELS], patch_artist=True, widths=.58,
                               medianprops={"color": "#202124", "linewidth": 1.5})
            for box, alpha, hatch in zip(boxes["boxes"], [.95, .5], ["", "//"], strict=True):
                box.set(facecolor=color, alpha=alpha, hatch=hatch)
            ax.set_title(f"{method} (n={len(values)})")
            ax.set_xticks([1, 2], ["fsaverage", "Maskface"])
            ax.grid(axis="y", alpha=.2)
        fig.suptitle(f"{strategy} · Matched fixed-HydroCel reconstructions")
        fig.supylabel("Unregistered HEAD diagnostic distance (mm)")
        fig.savefig(out / f"matched_{number:02d}_boxplots.png", dpi=220)
        plt.close(fig)

        fig, axes = plt.subplots(3, 4, figsize=(13, 9), sharey=True, layout="constrained")
        for ax, method, color in zip(axes.flat, methods, colors, strict=True):
            values = participant[(participant.strategy == strategy) & (participant.method == method)]
            for model, marker, filled in zip(MODELS, ["o", "s"], [color, "none"], strict=True):
                rows = values[values.model.eq(model)].sort_values("test_subject")
                ax.plot(rows.test_subject.str.removeprefix("sub-"), rows.median_mm, linestyle="none",
                        marker=marker, markerfacecolor=filled, markeredgecolor=color, label=model)
            ax.set_title(method)
            ax.grid(axis="y", alpha=.2)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle(f"{strategy} · Participant medians on matched runs")
        fig.supxlabel("Test participant")
        fig.supylabel("Unregistered HEAD diagnostic distance (mm)")
        fig.savefig(out / f"matched_{number:02d}_participants.png", dpi=220)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["audit", "summaries", "compare"], default="compare")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    out = args.output_root or MASK / f"13_fixed_hydrocel_{args.phase}"
    tracked = {str(Path(__file__).resolve()): policy.digest(Path(__file__))}

    def read(path):
        tracked[str(path.resolve())] = policy.digest(path)
        return path

    fsout = FS / "outputs"
    diag = fsout / "04_evaluate_diagnostics"
    ref_path = diag / "02_ground_truth_diagnostic_reference.csv"
    refs = pd.read_csv(read(ref_path))
    evaluation = json_read(read(diag / "12_evaluation_manifest.json"))
    require(evaluation["output_sha256"][ref_path.name] == tracked[str(ref_path)],
            "Audited stimulation reference table changed")
    require(len(refs) == 61 and refs.test_subject.nunique() == 7 and not refs.duplicated(KEY[:2]).any(),
            "Unexpected stimulation reference coverage")
    pooled_path = fsout / "11_pooled_no_digitization/03_pooled_selection.json"
    pooled = json_read(read(pooled_path))
    selected = pd.read_csv(read(pooled_path.parent / "01_selected_parameters.csv"))
    require(set(selected.method) == set(policy.METHODS) and len(selected) == 12
            and selected.configuration_all_pass.all() and selected.eligible.all(),
            "Unexpected pooled selected candidates")
    for row in selected.itertuples():
        config = pooled["configurations"][row.method]
        parameters = json.loads(row.configuration_parameters)
        for field in ("covariance_tmin_s", "covariance_tmax_s", "target_tmin_s", "target_tmax_s"):
            parameters[field] = float(parameters[field])
        require(row.configuration_key == config["configuration_key"]
                and parameters == config["parameters"],
                f"Pooled snapshot differs from selected candidate for {row.method}")
    require(pooled["runs"] == [list(pair) for pair in sorted(zip(refs.test_subject, refs.run))],
            "Unexpected pooled run inventory")
    forward_paths = [
        fsout / "02_template_forward_assumed_v1/01_forward_manifest.json",
        MASK / "02_maskface_forward_no_digitization/01_forward_manifest.json",
    ]
    (fs_fwd, fs_xyz), (mask_fwd, mask_xyz) = [audit_forward(p, read) for p in forward_paths]
    require(np.array_equal(fs_xyz, mask_xyz), "Fixed HEAD electrode coordinates differ")
    require(mask_fwd["anatomy_review"] == "PENDING", "Review limitation needs updating")
    import mne
    bem = mne.read_bem_solution(mask_fwd["bem_solution"], verbose=False)
    require(len(bem["surfs"]) == 3, "Expected existing three-layer Maskface BEM")
    roots = [
        [fsout / "03_reconstruct_assumed_v1", pooled_path.parent / "fsaverage"],
        [MASK / "03_maskface_reconstruct_no_digitization", MASK / "10_pooled_no_digitization"],
    ]
    frames, manifests = [], []
    for paths, model, fpath, forward in zip(
        roots, ["fsaverage", "average_seven_maskface"], forward_paths, [fs_fwd, mask_fwd], strict=True
    ):
        config_path = read(paths[0] / "05_resolved_configurations.json")
        configs = json_read(config_path)
        plan = pd.read_csv(read(paths[0] / "02_reconstruction_plan.csv")).set_index(PAIR).sort_index()
        blocks = []
        for root in paths:
            block, manifest = audit_ledger(root, model, fpath, forward,
                                           configs, pooled["configurations"], refs, read)
            if root == paths[1]:
                require(manifest["input_sha256"][str(pooled_path)] == tracked[str(pooled_path)],
                        "Pooled selection provenance differs")
            else:
                require(tracked[str(config_path)] == frozen_inputs(manifest)["resolved_configurations.json"],
                        "Resolved configuration snapshot changed")
                scheduled = block.set_index(PAIR).sort_index()
                require(plan.index.equals(scheduled.index)
                        and plan.configuration_key.equals(scheduled.configuration_key)
                        and plan.configuration_parameters.map(json.loads).equals(
                            scheduled.configuration_parameters.map(json.loads)), "Archived schedule differs from ledger")
            blocks.append(block)
            manifests.append(manifest)
        frames.append(pd.concat(blocks, ignore_index=True))
    require(all(frozen_inputs(m) == frozen_inputs(manifests[0])
                and m["versions"] == manifests[0]["versions"] for m in manifests[1:]),
            "Software, EEG inputs, or frozen policy differ")

    fs, mask = [frame.set_index(PAIR).sort_index() for frame in frames]
    require(fs.index.equals(mask.index), "Matched fit keys differ")
    require(fs.configuration_key.equals(mask.configuration_key)
            and fs.configuration_parameters.map(json.loads).equals(mask.configuration_parameters.map(json.loads)),
            "Fit configurations differ")
    both = fs.status.eq("PASS") & mask.status.eq("PASS")
    for field in SHARED_FIELDS:
        require(fs.loc[both, field].eq(mask.loc[both, field]).all(), f"Matched fits differ on {field}")
    old_path = read(diag / "01_run_level_diagnostics.csv")
    require(evaluation["output_sha256"][old_path.name] == tracked[str(old_path)],
            "Archived fsaverage diagnostics changed")
    old = pd.read_csv(old_path, low_memory=False)
    old = old.set_index(PAIR).sort_index()
    require(np.allclose(fs.loc[old.index, "distance_mm"], old.diagnostic_distance_mm, equal_nan=True),
            "Archived fsaverage diagnostic distances could not be reproduced")
    for script in (FS / "scripts/12_compare_parameter_strategies.py",
                   FS / "scripts/07_style_figures_like_no_warp.py",
                   REPO / "cross_subject_no_warp/scripts/09_visualize_results.py",
                   HERE.parent / "10_pooled_no_digitization/03_master_figure.py"):
        read(script)
    require(all(policy.digest(Path(p)) == h for p, h in tracked.items()), "Input changed during analysis")

    paired = pd.DataFrame({
        "configuration_key": fs.configuration_key,
        "fsaverage_status": fs.status, "maskface_status": mask.status,
        "fsaverage_failure_reason": fs.failure_reason, "maskface_failure_reason": mask.failure_reason,
        MODELS[0]: fs.distance_mm, MODELS[1]: mask.distance_mm,
    }).reset_index()
    paired["paired_pass"] = both.to_numpy()
    paired["maskface_minus_fsaverage_mm"] = paired[MODELS[1]] - paired[MODELS[0]]
    mask = mask.reset_index()
    coverage = pd.concat([
        frame.reset_index().groupby(["strategy", "method", "status"]).size().unstack(fill_value=0)
        .assign(model=model).reset_index()
        for frame, model in zip([fs, mask.set_index(PAIR)], MODELS, strict=True)
    ], ignore_index=True).fillna({"FAIL": 0})
    coverage["FAIL"] = coverage["FAIL"].astype(int)
    for frame in (mask, paired, coverage):
        frame["strategy"] = frame.strategy.map(LABELS)
    print(coverage.groupby(["model", "strategy"])[["PASS", "FAIL"]].sum().to_string())
    pilot = mask[mask.test_subject.eq("sub-01") & mask.run.eq("run-01")
                 & ((mask.strategy.eq(LABELS["Single-reference"]) & mask.reference_subject.eq("sub-02"))
                    | mask.strategy.eq(LABELS[POOL]))]
    require(pilot.groupby("strategy").size().to_dict() ==
            {LABELS["Single-reference"]: 12, LABELS[POOL]: 12}
            and pilot.status.eq("PASS").all(), "Pilot must cover 12 archived passing fits per strategy")
    if args.phase == "audit":
        return

    out = out.resolve()
    require(out.parent == MASK and not out.exists(), "Choose a fresh directory directly under Maskface outputs")
    out.mkdir()
    coverage.to_csv(out / "01_pass_fail.csv", index=False)
    pilot[PAIR + ["configuration_key", "configuration_parameters", "status"]].rename(
        columns={"status": "archived_status"}).to_csv(out / "13_pilot_schedule.csv", index=False)
    mask.to_csv(out / "02_maskface_fit_diagnostics.csv", index=False)
    mask_runs = run_units(mask, "distance_mm")
    mask_runs.to_csv(out / "03_maskface_run_diagnostics.csv", index=False)
    mask_stats = statistics(mask, ["strategy", "method"], "distance_mm")
    mask_stats.merge(coverage[coverage.model.eq(MODELS[1])].drop(columns="model"),
                     on=["strategy", "method"], validate="one_to_one").to_csv(
                         out / "04_maskface_method_statistics.csv", index=False)
    mask_participant = statistics(mask_runs, ["strategy", "method", "test_subject"], "distance_mm")
    mask_participant.to_csv(out / "05_maskface_participants.csv", index=False)
    ranking = statistics(mask_runs, ["strategy", "method"], "distance_mm").assign(model=MODELS[1])
    if args.phase == "compare":
        paired.to_csv(out / "07_matched_fit_diagnostics.csv", index=False)
        left = run_units(paired.assign(**{MODELS[0]: paired[MODELS[0]].where(paired.paired_pass)}), MODELS[0])
        right = run_units(paired.assign(**{MODELS[1]: paired[MODELS[1]].where(paired.paired_pass)}), MODELS[1])
        paired_runs = left.merge(right, on=["strategy", *KEY], validate="one_to_one")
        paired_runs["maskface_minus_fsaverage_mm"] = paired_runs[MODELS[1]] - paired_runs[MODELS[0]]
        paired_runs.to_csv(out / "08_matched_run_diagnostics.csv", index=False)
        groups = ["strategy", "method"]
        paired_long = paired_runs.melt(id_vars=["strategy", *KEY], value_vars=MODELS,
                                       var_name="model", value_name="distance_mm")
        paired_stats = statistics(paired_long, [*groups, "model"], "distance_mm")
        paired_stats.to_csv(out / "09_matched_method_statistics.csv", index=False)
        statistics(paired_runs, groups, "maskface_minus_fsaverage_mm").to_csv(
            out / "10_paired_differences.csv", index=False)
        participants = statistics(paired_long, [*groups, "model", "test_subject"], "distance_mm")
        participants.to_csv(out / "11_matched_participants.csv", index=False)
        ranking = pd.concat([ranking.assign(cohort="Maskface available runs"),
                             paired_stats.assign(cohort="Matched runs")], ignore_index=True)
        plot(out, mask_runs, paired_runs, participants)

    ranking["cohort"] = ranking.get("cohort", "Maskface available runs")
    for field in ("mean", "median"):
        ranking[f"{field}_rank"] = ranking.groupby(["model", "strategy", "cohort"])[f"{field}_mm"].rank(
            method="min").astype("Int64")
    ranking.to_csv(out / "06_method_rankings.csv", index=False)
    (out / "12_analysis_manifest.json").write_text(json.dumps({
        "phase": args.phase, "input_sha256": tracked, "expected_fits_per_model": COUNTS,
        "matching_keys": PAIR, "matched_pass_counts": paired.groupby("strategy").paired_pass.sum().to_dict(),
        "checked_fit_fields": SHARED_FIELDS, "single_reference_run_rule": "median of six successful fits",
        "metric": "Unregistered HEAD diagnostic distance in mm", "localization_error_valid": False,
        "limitations": LIMITATIONS,
    }, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
