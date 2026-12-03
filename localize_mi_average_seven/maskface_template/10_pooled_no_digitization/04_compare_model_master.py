#!/usr/bin/env python3
"""Compare the three Localize-MI conditions on their common LOSO fits."""

import argparse
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    experiment = Path(__file__).resolve().parents[2]
    output = experiment / "outputs"
    repo = experiment.parent
    fsaverage = repo / "cross_subject_fsaverage/template_montage_no_digitization"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=output / "12_compare_three_models_loso")
    out = parser.parse_args().output_root

    load_script = import_module("02_plot_results").load_script
    master = import_module("03_master_figure")
    comparison = load_script(fsaverage / "scripts", "12_compare_parameter_strategies")
    style = load_script(fsaverage / "scripts", "07_style_figures_like_no_warp")
    metadata, methods, families = style.no_warp_metadata(
        repo / "cross_subject_no_warp/scripts/09_visualize_results.py"
    )
    key = comparison.KEY
    require = comparison.require
    diag = fsaverage / "outputs/04_evaluate_diagnostics"
    pair_path = fsaverage / "outputs/06_compare_no_warp/tables/01_paired_jobs.csv"
    paired = pd.read_csv(pair_path, low_memory=False).query("strategy == 'LOSO'").set_index(key)
    fs = pd.read_csv(diag / "01_run_level_diagnostics.csv", low_memory=False).query("strategy == 'LOSO'").set_index(key)
    mask = pd.read_csv(
        output / "03_maskface_reconstruct_no_digitization/01_execution_status.csv", low_memory=False
    ).query("strategy == 'LOSO'")
    refs = pd.read_csv(diag / "02_ground_truth_diagnostic_reference.csv")
    require(mask.model_subject.eq("average_seven_maskface").all(), "Expected Maskface LOSO fits")
    mask = comparison.distances(mask, refs).set_index(key)
    for frame in (paired, fs, mask):
        require(frame.index.is_unique and set(frame.index) == set(paired.index), "LOSO job identities differ")
    fs, mask = fs.reindex(paired.index), mask.reindex(paired.index)
    require(len(paired) == 732 and len(refs) == 61
            and len(set(paired.index.get_level_values("test_subject"))) == 7,
            "Expected the 61-run, seven-subject LOSO schedule")
    require(paired.metric.eq("unregistered_HEAD_coordinate_separation_mm").all()
            and np.allclose(fs.diagnostic_distance_mm, paired.template_distance_mm, equal_nan=True),
            "fsaverage ledger does not match the audited no-warp comparison")
    for name in ("reference_subject", "configuration_key"):
        require(paired[name].eq(fs[name]).all() and paired[name].eq(mask[name]).all(),
                f"LOSO {name} differs across models")
    require(all(paired.configuration_parameters.map(json.loads).eq(frame.configuration_parameters.map(json.loads)).all()
                for frame in (fs, mask)), "LOSO parameter definitions differ")
    for name in ("eeg_data_sha256", "epoch_times_sha256", "actual_channels_json", "stimulation_pair", "hemisphere"):
        require(fs[name].eq(mask[name]).all(), f"Maskface and fsaverage differ on {name}")

    models = ("Cross-subject no warp", "fsaverage", "Average-Seven Maskface")
    data = pd.DataFrame({
        models[0]: paired.no_warp_distance_mm.where(paired.no_warp_status.eq("PASS")),
        models[1]: paired.template_distance_mm.where(paired.template_status.eq("PASS")),
        models[2]: mask.distance_mm.where(mask.status.eq("PASS")),
    })
    matched = data.loc[np.isfinite(data).all(axis=1)].reset_index()
    require(set(matched.method) == set(methods), "Missing matched data for a method")
    out.mkdir(parents=True, exist_ok=False)
    matched.to_csv(out / "00_master_three_models_plot_values.csv", index=False, float_format="%.9f")
    master.render_master(
        matched, models, metadata, methods, families, style, out,
        "three_models", "model", "Localize-MI · LOSO comparison across three models",
        f"{len(matched)} matched run–method pairs · Same LOSO parameter configurations"
        " · Unregistered HEAD distances",
    )
    omitted = data.loc[~np.isfinite(data).all(axis=1)].reset_index()
    omitted.to_csv(out / "excluded_run_methods.csv", index=False)
    medians = matched[list(models)].median()
    (out / "REPORT.md").write_text(
        "# Localize-MI three-model comparison\n\n"
        f"LOSO was used for all three models. The panel uses {len(matched)} of {len(data)} "
        "run–method pairs with successful fits in all three conditions. "
        "The no-warp and fsaverage distances come from the existing paired comparison. "
        "Maskface distances were recomputed from its saved peak coordinates and the same audited stimulation references. "
        "LOSO reference owners and configuration parameters were checked across the three conditions.\n\n"
        "The metric is unregistered HEAD-coordinate distance. Cross-subject no warp uses the original reference-subject "
        "geometry. fsaverage and Average-Seven Maskface use their respective template anatomy and the same fixed "
        "montage. Differences can reflect both anatomy and sensor geometry.\n\n"
        "| Model | Overall median (mm) |\n| --- | ---: |\n"
        + "".join(f"| {model} | {medians[model]:.2f} |\n" for model in models)
    )
    print(medians.to_string())
    print(f"{len(matched)}/{len(data)} matched run–method pairs")
    print(out)


if __name__ == "__main__":
    main()
