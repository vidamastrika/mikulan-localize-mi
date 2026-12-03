#!/usr/bin/env python3
"""Render the matched Maskface strategy comparison in the 00 master format."""

import argparse
from importlib import import_module
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def main():
    experiment = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root", type=Path,
        default=experiment / "outputs/11_compare_maskface_parameter_strategies",
    )
    root = parser.parse_args().results_root

    load_script = import_module("02_plot_results").load_script
    repo = experiment.parent
    style = load_script(
        repo / "cross_subject_fsaverage/template_montage_no_digitization/scripts",
        "07_style_figures_like_no_warp",
    )
    metadata, methods, families = style.no_warp_metadata(
        repo / "cross_subject_no_warp/scripts/09_visualize_results.py"
    )
    strategies = ("Pooled", "LOSO", "Single Reference")
    runs = pd.read_csv(root / "01_run_method_distances.csv")
    matched_mask = np.isfinite(runs[list(strategies)]).all(axis=1)
    if (runs.duplicated(["test_subject", "run", "method"]).any()
            or not matched_mask.equals(runs["matched_all_strategies"])
            or not runs.loc[matched_mask, "single_reference_passes"].eq(6).all()
            or set(runs.loc[matched_mask, "method"]) != set(methods)):
        raise ValueError("Expected unique matched run–method data and six Single Reference fits per pair")
    matched = runs.loc[matched_mask]
    render_master(
        matched, strategies, metadata, methods, families, style, root,
        "three_strategies", "strategy", "Average-Seven Maskface · Pooled, LOSO and Single Reference",
        f"{len(matched)} matched run–method pairs · Single Reference uses the median of six successful fits"
        " · Pooled parameter selection is in-sample",
    )
    print(f"{len(matched)}/{len(runs)} matched run–method pairs")


def render_master(matched, series, metadata, methods, families, style, root, suffix, category, title, caption):
    centers = np.arange(1, len(methods) + 1)
    colors = plt.get_cmap("tab20")([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 5])
    offsets = (-.25, 0, .25)
    opacities = (.95, .65, .40)
    hatches = ("", "//", "xx")
    statistics = []
    fig, ax = plt.subplots(figsize=(19.5, 10))
    for method, center, color in zip(methods, centers, colors, strict=True):
        subset = matched.loc[matched.method.eq(method)]
        for label, offset, alpha, hatch in zip(series, offsets, opacities, hatches, strict=True):
            values = subset[label]
            q1, q3 = values.quantile([.25, .75])
            statistics.append(dict(
                **{"method": method, category: label}, N=len(values), Mean_mm=values.mean(),
                Median_mm=values.median(), SD_mm=values.std(), Q1_mm=q1, Q3_mm=q3,
                IQR_mm=q3 - q1, Min_mm=values.min(), Max_mm=values.max(),
            ))
            ax.boxplot(
                values, positions=[center + offset], widths=.22, patch_artist=True, manage_ticks=False,
                boxprops=dict(facecolor=color, edgecolor="#343434", linewidth=.85, alpha=alpha, hatch=hatch),
                medianprops=dict(color="black", linewidth=1.9),
                whiskerprops=dict(color="#545454", linewidth=.9),
                capprops=dict(color="#545454", linewidth=.9),
                flierprops=dict(marker=".", markersize=2.5, markeredgecolor=color, alpha=.3),
            )

    ax.set_xticks(centers, methods)
    style.decorate(fig, metadata, methods, families)
    ax.set_title(title, fontsize=17, weight="bold", pad=22)
    ax.set_ylabel("Unregistered HEAD diagnostic distance (mm)", fontsize=12)
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    ax.legend(
        handles=[Patch(facecolor="#6f7780", edgecolor="#343434", alpha=alpha, hatch=hatch, label=label)
                 for label, alpha, hatch in zip(series, opacities, hatches, strict=True)],
        ncols=3, loc="upper right", title=category.capitalize(),
    )
    fig.text(
        .5, .07,
        caption,
        ha="center", fontsize=10,
    )
    fig.subplots_adjust(left=.075, right=.985, top=.91, bottom=.31)
    fig.savefig(root / f"00_master_{suffix}_boxplot.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    pd.DataFrame(statistics).round(3).to_csv(root / f"00_master_{suffix}_statistics.csv", index=False)


if __name__ == "__main__":
    main()
