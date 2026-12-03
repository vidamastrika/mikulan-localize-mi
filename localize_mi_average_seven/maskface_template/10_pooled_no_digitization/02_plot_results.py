#!/usr/bin/env python3
"""Compare three parameter strategies on the shared average-seven Maskface forward."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import pandas as pd


def load_script(directory, filename):
    spec = spec_from_file_location(filename, directory / f"{filename}.py")
    script = module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def forward_digest(results):
    manifest = json.loads((results / "06_frozen_run_manifest.json").read_text())
    (digest,) = [
        digest for path, digest in manifest["input_sha256"].items()
        if Path(path).name == "template_average_seven_maskface-fwd.fif"
    ]
    return digest


def main():
    experiment = Path(__file__).resolve().parents[2]
    outputs = experiment / "outputs"
    repo = experiment.parent
    fsaverage = repo / "cross_subject_fsaverage/template_montage_no_digitization"
    comparison = load_script(fsaverage / "scripts", "12_compare_parameter_strategies")
    style = load_script(fsaverage / "scripts", "07_style_figures_like_no_warp")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled-root", type=Path, default=outputs / "10_pooled_no_digitization")
    parser.add_argument("--prior-root", type=Path, default=outputs / "03_maskface_reconstruct_no_digitization")
    parser.add_argument("--output-root", type=Path, default=outputs / "11_compare_maskface_parameter_strategies")
    args = parser.parse_args()

    metadata, methods, _ = style.no_warp_metadata(
        repo / "cross_subject_no_warp/scripts/09_visualize_results.py"
    )
    pooled = pd.read_csv(args.pooled_root / "01_execution_status.csv", low_memory=False)
    prior = pd.read_csv(args.prior_root / "01_execution_status.csv", low_memory=False)
    refs = pd.read_csv(
        fsaverage / "outputs/04_evaluate_diagnostics/02_ground_truth_diagnostic_reference.csv"
    )
    key = comparison.KEY
    require = comparison.require
    require(prior.forward_sha256.eq(forward_digest(args.pooled_root)).all()
            and forward_digest(args.prior_root) == forward_digest(args.pooled_root),
            "All strategies must use the same Maskface forward")
    require(all(frame.model_subject.eq("average_seven_maskface").all()
                and frame.status.isin(["PASS", "FAIL"]).all()
                for frame in (pooled, prior)), "Expected complete Maskface ledgers")
    require(pooled.strategy.eq("Pooled-all-subjects").all()
            and pooled.assessment.eq("in_sample").all()
            and set(prior.strategy) == {"LOSO", "Single-reference"}, "Unexpected strategies")
    subjects = set(refs.test_subject)
    require(len(subjects) == 7 and len(refs) == 61
            and not refs.duplicated(key[:2]).any(), "Expected 61 audited runs across seven subjects")
    expected = {
        (*run, method) for run in refs[key[:2]].itertuples(index=False, name=None)
        for method in methods
    }
    loso = prior.loc[prior.strategy.eq("LOSO")]
    single = prior.loc[prior.strategy.eq("Single-reference")]
    require(all(len(frame) == len(expected)
                and set(frame[key].itertuples(index=False, name=None)) == expected
                for frame in (pooled, loso)), "Pooled and LOSO schedules must match the audited runs")
    expected_single = {
        (*job, ref) for job in expected for ref in subjects if ref != job[0]
    }
    single_key = key + ["reference_subject"]
    require(len(single) == len(expected_single)
            and set(single[single_key].itertuples(index=False, name=None)) == expected_single,
            "Expected six other references per run and method")

    pooled_distance = comparison.distances(pooled, refs).set_index(key).distance_mm
    loso_distance = comparison.distances(loso, refs).set_index(key).distance_mm
    single_stats = comparison.distances(single, refs).groupby(key).distance_mm.agg(
        single_reference_passes="count", median="median"
    )
    runs = pd.DataFrame({
        "Pooled": pooled_distance,
        "LOSO": loso_distance,
        "Single Reference": single_stats["median"].where(single_stats.single_reference_passes.eq(6)),
        "single_reference_passes": single_stats.single_reference_passes,
    }).reset_index()
    strategies = comparison.STRATEGIES
    runs["matched_all_strategies"] = runs[strategies].notna().all(axis=1)
    matched = runs.loc[runs.matched_all_strategies]
    require(set(matched.method) == set(methods), "Expected matched data for every method")

    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "01_run_method_distances.csv", index=False, float_format="%.6f")
    ylabel = "Unregistered HEAD diagnostic distance (mm)"
    plt = comparison.plt
    fig, axes = plt.subplots(3, 4, figsize=(13, 9), sharey=True, layout="constrained")
    for ax, method in zip(axes.flat, methods, strict=True):
        group = matched.loc[matched.method.eq(method)]
        comparison.boxes(ax, [group[strategy] for strategy in strategies])
        method_meta = metadata[method]
        ax.set_title(f"{method} ({method_meta['year']}) · n={len(group)}\n{method_meta['group']}", fontsize=10)
        ax.set_xticks([])
    for ax in axes[-1]:
        ax.set_xticks([1, 2, 3], ["Pooled", "LOSO", "Single ref."], fontsize=8)
    fig.suptitle("Average-seven Maskface with fixed electrodes · paired parameter strategies")
    fig.supylabel(ylabel)
    fig.savefig(out / "02_boxplots_by_method.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    comparison.boxes(ax, [matched[strategy] for strategy in strategies])
    ax.set_xticks([1, 2, 3], strategies)
    ax.set_ylabel(ylabel)
    ax.set_title(f"Average-seven Maskface · {len(matched)} matched run–method pairs")
    fig.savefig(out / "03_boxplot_all_methods.png", dpi=220)
    plt.close(fig)
    print(f"{len(matched)}/{len(runs)} matched run–method pairs")
    print(matched[strategies].median().round(2).to_string())
    print(out)


if __name__ == "__main__":
    main()
