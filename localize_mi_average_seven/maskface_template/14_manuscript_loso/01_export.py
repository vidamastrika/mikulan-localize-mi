#!/usr/bin/env python3
"""Export the Maskface Average-Seven LOSO results for Section VI."""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AUDIT_PATH = HERE.parent / "13_fixed_hydrocel_comparison/01_analyze.py"
spec = importlib.util.spec_from_file_location("fixed_hydrocel_audit", AUDIT_PATH)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

METHODS = ["MNE", "dSPM", "sLORETA", "eLORETA", "MxNE", "irMxNE",
           "Continuous-ECD", "RAP-MUSIC", "LCMV", "Gamma-MAP", "Champagne", "SESAME"]
COLORS = ["#4C78A8", "#E45756", "#54A24B", "#E377A9", "#EDC442", "#9B86CB",
          "#9C6B4E", "#80848A", "#72B5DE", "#F58518", "#804A96", "#A1C76B"]
MARKERS = ["o", "s", "^", "D", "P", "o", "v", "X", "h", "^", "s", "D"]
DASHED = {"irMxNE", "Gamma-MAP", "Champagne", "SESAME"}
DISTANCE = "raw_head_coordinate_distance_mm"
FSOUT = audit.FS / "outputs"
REFERENCE = FSOUT / "10_visualize_template_performance"
PAIR = audit.PAIR
require = audit.require


def retrieve(read):
    diag = FSOUT / "04_evaluate_diagnostics"
    evaluation = audit.json_read(read(diag / "12_evaluation_manifest.json"))
    require(evaluation["registration_applied"] is False, "Expected unregistered diagnostics")
    for name in ("01_run_level_diagnostics.csv", "02_ground_truth_diagnostic_reference.csv"):
        require(audit.policy.digest(read(diag / name)) == evaluation["output_sha256"][name],
                f"Archived reference or diagnostic file changed: {name}")
    refs = pd.read_csv(diag / "02_ground_truth_diagnostic_reference.csv")
    require(len(refs) == 61 and refs.test_subject.nunique() == 7
            and not refs.duplicated(PAIR[:2]).any(), "Unexpected reference run coverage")

    forward_paths = [FSOUT / "02_template_forward_assumed_v1/01_forward_manifest.json",
                     audit.MASK / "02_maskface_forward_no_digitization/01_forward_manifest.json"]
    (fs_forward, fs_xyz), (mask_forward, mask_xyz) = [audit.audit_forward(p, read) for p in forward_paths]
    require(np.array_equal(fs_xyz, mask_xyz), "Fixed HydroCel-256 positions differ")
    roots = [FSOUT / "03_reconstruct_assumed_v1", audit.MASK / "03_maskface_reconstruct_no_digitization"]
    models = ["fsaverage", "average_seven_maskface"]
    fits, inputs = [], []
    for root, model, fpath, forward in zip(roots, models, forward_paths,
                                          [fs_forward, mask_forward], strict=True):
        config_path = read(root / "05_resolved_configurations.json")
        ledger, manifest = audit.audit_ledger(root, model, fpath, forward, audit.json_read(config_path),
                                              None, refs, read)
        frozen = audit.frozen_inputs(manifest)
        require(audit.policy.digest(config_path) == frozen["resolved_configurations.json"],
                f"Resolved configuration snapshot changed: {root}")
        inputs.append((frozen, manifest["versions"]))
        loso = ledger[ledger.strategy.eq("LOSO")].set_index(PAIR).sort_index()
        require(len(loso) == 732 and loso.index.is_unique and loso.status.eq("PASS").all()
                and set(loso.index.get_level_values("method")) == set(METHODS)
                and loso.montage_template_subject.eq("GSN-HydroCel-256_common_template").all(),
                f"Expected 732 passing fixed-montage LOSO fits: {root}")
        fits.append(loso)
    fs, mask = fits
    require(inputs[0] == inputs[1] and fs.index.equals(mask.index),
            "Frozen policies, EEG inputs, software or LOSO identities differ")
    fields = [*audit.SHARED_FIELDS, "configuration_key", "peak_selection_policy"]
    for field in fields:
        require(fs[field].eq(mask[field]).all(), f"LOSO fits differ on {field}")
    require(fs.configuration_parameters.map(json.loads).equals(mask.configuration_parameters.map(json.loads)),
            "LOSO parameter configurations differ")

    sources = [(diag / "01_run_level_diagnostics.csv", "diagnostic_distance_mm", fs),
               (audit.MASK / "13_fixed_hydrocel_compare/02_maskface_fit_diagnostics.csv",
                "distance_mm", mask)]
    distances = []
    for path, column, fits_model in sources:
        archive = pd.read_csv(read(path), usecols=[*PAIR, column, "status"])
        archive = archive[archive.strategy.eq("LOSO")].set_index(PAIR).sort_index()
        require(archive.index.equals(fits_model.index) and archive.status.eq("PASS").all()
                and np.allclose(archive[column], fits_model.distance_mm, rtol=0, atol=1e-8),
                f"Saved distances do not match the original estimated and reference coordinates: {path}")
        distances.append(archive[column])
    return pd.DataFrame({"fsaverage_mm": distances[0], DISTANCE: distances[1]}).reset_index()


def summaries(pairs):
    grouped = pairs.groupby("method")[DISTANCE]
    methods = grouped.agg(N="count", mean_mm="mean", median_mm="median", sd_mm="std",
                          min_mm="min", max_mm="max")
    methods["q1_mm"] = grouped.quantile(.25)
    methods["q3_mm"] = grouped.quantile(.75)
    methods["iqr_mm"] = methods.q3_mm - methods.q1_mm
    methods = methods[["N", "mean_mm", "median_mm", "sd_mm", "q1_mm", "q3_mm",
                       "iqr_mm", "min_mm", "max_mm"]].sort_values("median_mm")
    participants = pairs.groupby(["test_subject", "method"])[DISTANCE].agg(
        N="count", median_mm="median", mean_mm="mean", sd_mm="std").reset_index()
    participants["method"] = pd.Categorical(participants.method, METHODS, ordered=True)
    participants = participants.sort_values(["test_subject", "method"])
    require(methods.N.eq(61).all() and len(participants) == 84, "Unexpected summary denominators")
    comparison = pairs.groupby("method").agg(
        N_paired=(DISTANCE, "size"),
        fsaverage_mean_mm=("fsaverage_mm", "mean"), fsaverage_median_mm=("fsaverage_mm", "median"),
        maskface_mean_mm=(DISTANCE, "mean"), maskface_median_mm=(DISTANCE, "median")).reindex(METHODS)
    return methods, participants, comparison


def boxplot(ax, pairs, label_methods):
    for index, (method, color) in enumerate(zip(METHODS, COLORS, strict=True), 1):
        data = pairs.loc[pairs.method.eq(method), DISTANCE]
        ax.boxplot(data, positions=[index], widths=.55, patch_artist=True, manage_ticks=False,
                   whis=1.5, showfliers=True, boxprops={"facecolor": color, "alpha": .82},
                   medianprops={"color": "#202020", "linewidth": 1.2},
                   flierprops={"marker": "o", "markerfacecolor": "none", "markersize": 2.6,
                               "markeredgecolor": color, "markeredgewidth": .6})
    for boundary in (4.5, 6.5, 8.5, 9.5):
        ax.axvline(boundary, color="#dedede", linewidth=.65, zorder=0)
    ax.set(xlim=(.5, 12.5), ylabel="Raw head-coordinate\ndistance (mm)")
    ax.set_xticks(range(1, 13) if label_methods else [])
    if label_methods:
        wrapped = {"Continuous-ECD": "Continuous-\nECD", "Gamma-MAP": "Gamma-\nMAP"}
        labels = [wrapped.get(method, method) for method in METHODS]
        ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_title("(a)", loc="left", fontweight="bold", pad=4)


def profile(ax, participants):
    for method, color, marker in zip(METHODS, COLORS, MARKERS, strict=True):
        data = participants[participants.method.eq(method)]
        ax.plot(data.test_subject, data.median_mm, label=method, color=color, marker=marker,
                linestyle="--" if method in DASHED else "-", markersize=4.2, linewidth=.9)
    ax.set(xlabel="Held-out participant", ylabel="Median raw head-coordinate\ndistance (mm)")
    ax.set_title("(b)", loc="left", fontweight="bold", pad=4)
    handles, labels = ax.get_legend_handles_labels()
    order = [i for pair in zip(range(6), range(6, 12), strict=True) for i in pair]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], ncol=6, frameon=False,
              loc="upper center", bbox_to_anchor=(.47, -.29), fontsize=7.7,
              handlelength=1.35, handletextpad=.35, columnspacing=.95)


def figures(out, pairs, participants):
    out.mkdir()
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 8.5,
                         "axes.titlesize": 8.5, "axes.spines.right": False, "axes.spines.top": False}):
        for panels, height, name in [
            ("a", 2.1, "01_maskface_loso_method_boxplot.png"),
            ("b", 2.7, "02_maskface_loso_participant_medians.png"),
            ("ab", 4.1, "03_maskface_loso_combined.png"),
        ]:
            fig, axes = plt.subplots(len(panels), 1, figsize=(7.16, height), squeeze=False)
            fig.subplots_adjust(left=.13, right=.985, top=.94 if panels == "ab" else .885,
                                bottom={"a": .19, "b": .335, "ab": .21}[panels], hspace=.24)
            for panel, ax in zip(panels, axes.flat, strict=True):
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#e3e3e3", linewidth=.6)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
                if panel == "a":
                    boxplot(ax, pairs, panels == "a")
                else:
                    profile(ax, participants)
            fig.savefig(out / name, dpi=600)
            plt.close(fig)


def manuscript(methods, participants):
    profiles = participants.groupby("test_subject").median_mm.median().sort_values()
    ranges = participants.groupby("method", observed=True).median_mm.agg(["min", "max"])
    ranges["span_mm"] = ranges["max"] - ranges["min"]
    most_variable = ranges.span_mm.idxmax()
    gamma = ranges.loc["Gamma-MAP"]
    low = participants.loc[participants.median_mm.idxmin()]
    high = participants.loc[participants.median_mm.idxmax()]
    first, second = methods.index[:2]
    lowest_mean, lowest_sd = methods.mean_mm.idxmin(), methods.sd_mm.idxmin()
    highest_median, highest_mean = methods.median_mm.idxmax(), methods.mean_mm.idxmax()

    def val(method, column):
        return f"{methods.at[method, column]:.3f}"

    def participant_values(series):
        return " and ".join(f"{name} ({value:.3f} mm)" for name, value in series.items())

    if highest_median == highest_mean:
        highest = (f"{highest_median} had the highest median ({val(highest_median, 'median_mm')} mm) "
                   f"and mean ({val(highest_mean, 'mean_mm')} mm).")
    else:
        highest = (f"{highest_median} had the highest median ({val(highest_median, 'median_mm')} mm), "
                   f"and {highest_mean} had the highest mean ({val(highest_mean, 'mean_mm')} mm).")
    paragraphs = [
        "All 732 LOSO reconstructions using the Maskface Average-Seven template and fixed "
        "GSN-HydroCel-256 montage succeeded, with zero failures. Each of the 12 inverse "
        "methods was evaluated on 61 stimulation runs across seven held-out participants.",
        f"Across inverse methods, median raw head-coordinate distances ranged from "
        f"{val(first, 'median_mm')} to {val(highest_median, 'median_mm')} mm. "
        f"{first} had the lowest median ({val(first, 'median_mm')} mm), followed by "
        f"{second} ({val(second, 'median_mm')} mm). {lowest_mean} had the lowest mean "
        f"({val(lowest_mean, 'mean_mm')} mm), and {lowest_sd} had the lowest standard "
        f"deviation ({val(lowest_sd, 'sd_mm')} mm). {highest}",
        f"The median across the 12 method-specific medians was highest for "
        f"{participant_values(profiles.iloc[-2:][::-1])} and lowest for "
        f"{participant_values(profiles.iloc[:2])}. The largest participant--method median "
        f"was {high.median_mm:.3f} mm ({high.method}, {high.test_subject}), and the smallest "
        f"was {low.median_mm:.3f} mm ({low.method}, {low.test_subject}). {most_variable} "
        f"had the widest range of participant medians ({ranges.at[most_variable, 'span_mm']:.3f} mm). "
        f"The Gamma-MAP participant medians ranged from {gamma['min']:.3f} to {gamma['max']:.3f} mm.",
    ]
    return paragraphs, profiles, ranges


def latex(paragraphs, methods):
    rows = []
    for row in methods.itertuples():
        values = [row.Index, str(row.N), *(f"{x:.3f}" for x in row[2:])]
        rows.append(" & ".join(values) + r" \\")
    return "\n\n".join([r"\subsection{Maskface Average-Seven localization performance}",
                       *paragraphs]) + "\n\n" + "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Raw head-coordinate distance (mm) for Maskface Average-Seven LOSO reconstructions. "
        r"Methods are sorted by median. SD denotes sample standard deviation, Q1 and Q3 denote "
        r"the first and third quartiles, and IQR is Q3 minus Q1.}",
        r"\label{tab:maskface-average-seven-loso}",
        r"\small",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\hline",
        r"Method & $N$ & Mean & Median & SD & Q1 & Q3 & IQR & Min & Max \\",
        r"\hline",
        *rows,
        r"\hline",
        r"\end{tabular}",
        r"\end{table*}",
    ]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=audit.MASK / "14_manuscript_loso")
    out = parser.parse_args().output_root.resolve()
    require(not out.exists(), f"Choose a fresh output directory: {out}")
    inputs = {}

    def read(path):
        inputs[str(path.resolve())] = audit.policy.digest(path)
        return path

    for path in (Path(__file__), AUDIT_PATH, audit.FS / "scripts/12_compare_parameter_strategies.py"):
        read(path)
    pairs = retrieve(read)
    methods, participants, comparison = summaries(pairs)

    # Check the manuscript comparator independently of the reconstruction ledger.
    fs_reference = pd.read_csv(read(REFERENCE / "04_method_summary.csv")).set_index("method").loc[METHODS]
    require(np.allclose(comparison[["N_paired", "fsaverage_mean_mm", "fsaverage_median_mm"]],
                        fs_reference[["N", "mean_mm", "median_mm"]], rtol=0, atol=1e-8),
            "fsaverage run-level comparison differs from the Section VI-C table")
    fs_participants = pd.read_csv(read(REFERENCE / "05_participant_summary.csv")).set_index(
        ["test_subject", "method"]).sort_index()
    fs_runs = pairs.groupby(["test_subject", "method"]).fsaverage_mm.agg(
        N="count", mean_mm="mean", median_mm="median", sd_mm="std")
    require(fs_runs.index.equals(fs_participants.index)
            and np.allclose(fs_runs, fs_participants[fs_runs.columns], rtol=0, atol=1e-8),
            "fsaverage run-level participant values differ from the Section VI-C table")
    for name in ("REPORT.md", "01_template_based_combined.png", "02_template_distance_boxplot.png",
                 "03_template_participant_profile.png"):
        read(REFERENCE / name)
    require(all(audit.policy.digest(Path(p)) == h for p, h in inputs.items()),
            "Inputs changed while retrieving results")

    paragraphs, profiles, ranges = manuscript(methods, participants)
    rankings = methods[["median_mm", "mean_mm", "sd_mm"]].copy()
    for metric in ("median", "mean", "sd"):
        rankings[f"{metric}_rank"] = rankings[f"{metric}_mm"].rank(method="min").astype(int)
    rankings = rankings.join(ranges.add_prefix("participant_median_"))

    out.mkdir(parents=True)
    methods.to_csv(out / "01_maskface_loso_method_statistics.csv")
    participants.to_csv(out / "02_maskface_loso_participant_statistics.csv", index=False)
    rankings.to_csv(out / "03_maskface_loso_method_rankings.csv")
    comparison.to_csv(out / "04_fsaverage_maskface_loso_comparison.csv")
    (out / "05_maskface_loso_results.tex").write_text(latex(paragraphs, methods))
    figures(out / "figures", pairs, participants)

    counts = participants.groupby("test_subject").N.first()
    report = ["# Section VI · Maskface Average-Seven LOSO results", "",
              *(p.replace("participant--method", "participant–method") + "\n" for p in paragraphs),
              "### Participant profiles", "",
              "| Held-out participant | Runs per method | Median across method medians (mm) |",
              "| --- | ---: | ---: |",
              *(f"| {s} | {counts[s]} | {v:.3f} |" for s, v in profiles.sort_index().items()),
              "", "### Paired fsaverage comparison", "",
              "Each method has 61 paired runs. Both models used the same fixed HydroCel positions, "
              "EEG preprocessing, channel subsets, inverse parameters, peak-selection policy, and "
              "HEAD-coordinate stimulation references. The paired table is separate from the primary subsection.",
              "", "### Measurement and figure provenance", "",
              "Raw head-coordinate distance is the Euclidean separation between the saved template-head "
              "peak and individual-head stimulation midpoint in their respective unregistered coordinate frames. "
              "It is a diagnostic measure. Anatomical approval of Maskface remains pending and the channel "
              "correspondence remains assumed and unverified. All seven participants contributed MRI data "
              "to Average-Seven. LOSO holds participants out of inverse parameter selection only.",
              "", "The archived fsaverage Section VI-C report and figure PNGs were available. "
              "The original plotting source and exact font settings were unavailable. Figure style was "
              "reproduced from the archived PNGs, with matching panel order, palette, labels, "
              "pixel dimensions, and 600 dpi. Font sizes were inferred from the reference images.",
              "", "Regenerate from the repository root with a fresh output directory.", "", "```bash",
              "MNE_DONTWRITE_HOME=true MPLCONFIGDIR=/tmp/maskface-mpl .venv/bin/python "
              f"{Path(__file__).resolve().relative_to(audit.REPO)} "
              "--output-root localize_mi_average_seven/outputs/14_manuscript_loso_reproduction",
              "```", ""]
    (out / "REPORT.md").write_text("\n".join(report))
    manifest = {
        "inputs_sha256": inputs,
        "outputs_sha256": {str(p.relative_to(out)): audit.policy.digest(p)
                           for p in sorted(out.rglob("*")) if p.is_file()},
        "denominators": {"participants": 7, "runs": 61, "methods": 12, "pass": 732, "fail": 0,
                         "paired_fits": len(pairs), "runs_per_participant_per_method": counts.to_dict()},
        "analysis": "LOSO only",
        "pairing_keys": PAIR,
        "montage": "Fixed GSN-HydroCel-256 (ASSUMED_UNVERIFIED)",
        "distance": "Saved Euclidean separation in unregistered HEAD coordinates (mm)",
        "sd": "Sample standard deviation (N - 1)",
        "quartiles": "Pandas linear interpolation, Q1 = 25th percentile, Q3 = 75th percentile",
        "iqr": "Q3 minus Q1",
        "participant_profile": "Median of the twelve method-specific participant medians",
        "participant_variation": "Maximum minus minimum across the seven participant medians per method",
        "ranking": "Ascending, ties receive the minimum rank",
        "boxplots": "Tukey whiskers to outermost observations within 1.5 IQR, outliers displayed",
        "presentation": {"digits_after_decimal": 3, "dpi": 600, "width_inches": 7.16,
                         "font_sizes": "Inferred from archived fsaverage PNGs"},
        "software_versions": {"pandas": pd.__version__, "numpy": np.__version__,
                              "matplotlib": matplotlib.__version__},
    }
    (out / "06_reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
