"""Export publication figures and the run-level or summary values used in them."""
import os
import statistics

from common import METHODS, RAW, SCENARIOS, STAGES, TOTAL, parser, read_csv, write_csv
from summary import group_rows, repeated_units

LABELS = ("Within-subject", "Cross-subject", "LOSO fsaverage", "LOSO Average-Seven")
COLORS = dict(zip(SCENARIOS, ("#0072B2", "#D55E00", "#009E73", "#CC79A7")))
METHOD_LABELS = {"Continuous-ECD": "ECD"}
STAGE_LABELS = ("Input preparation", "Inverse reconstruction", "Distance evaluation")


def boxplot(ax, series, positions, color, width):
    for values, position in zip(series, positions):
        if values:
            ax.boxplot(values, positions=[position], widths=width, patch_artist=True, manage_ticks=False,
                       boxprops=dict(facecolor=color, edgecolor=color, alpha=.56),
                       medianprops=dict(color="#17202a", linewidth=1.2),
                       whiskerprops=dict(color=color), capprops=dict(color=color),
                       flierprops=dict(marker=".", markersize=2, markeredgecolor=color, alpha=.55))


# Method order and styling from the manuscript template-based figure.
MANUSCRIPT_METHODS = ("MNE", "dSPM", "sLORETA", "eLORETA", "MxNE", "irMxNE",
                      "Continuous-ECD", "RAP-MUSIC", "LCMV", "Gamma-MAP", "Champagne", "SESAME")
MANUSCRIPT_COLORS = ("#4C78A8", "#E45756", "#54A24B", "#E377A9", "#EDC442", "#9B86CB",
                     "#9C6B4E", "#80848A", "#72B5DE", "#F58518", "#804A96", "#A1C76B")
MANUSCRIPT_MARKERS = ("o", "s", "^", "D", "P", "o", "v", "X", "h", "^", "s", "D")
DASHED_METHODS = {"irMxNE", "Gamma-MAP", "Champagne", "SESAME"}


def manuscript_box(ax, values, position, color):
    if values:
        ax.boxplot(values, positions=[position], widths=.55, patch_artist=True, manage_ticks=False,
                   boxprops={"facecolor": color, "edgecolor": "#202020", "alpha": .82},
                   medianprops={"color": "#202020", "linewidth": 1.2},
                   whiskerprops={"color": "#202020"}, capprops={"color": "#202020"},
                   flierprops={"marker": "o", "markerfacecolor": "none", "markersize": 3,
                               "markeredgecolor": color, "markeredgewidth": .7})


def manuscript_runtime(plt, line_type, groups, units, field, ylabel, directory, stem):
    values = [row[field] for row in units if row[field] != ""]
    wrapped = {**METHOD_LABELS, "Gamma-MAP": "Gamma-\nMAP"}
    palette = dict(zip(MANUSCRIPT_METHODS, MANUSCRIPT_COLORS))
    handles = [line_type([], [], color=color, marker=marker, label=METHOD_LABELS.get(method, method), linewidth=1.2,
                         linestyle="--" if method in DASHED_METHODS else "-")
               for method, color, marker in zip(MANUSCRIPT_METHODS, MANUSCRIPT_COLORS, MANUSCRIPT_MARKERS)]
    for scenario, label in zip(SCENARIOS, LABELS):
        fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
        for i, method in enumerate(MANUSCRIPT_METHODS, 1):
            series = [r[field] for r in groups.get((scenario, method), []) if r[field] != ""]
            manuscript_box(ax, series, i, palette[method])
        for boundary in (4.5, 6.5, 8.5, 9.5):
            ax.axvline(boundary, color="#dedede", linewidth=.65, zorder=0)
        ax.set(xlim=(.5, 12.5), ylabel=ylabel, axisbelow=True)
        ax.set_xticks(range(1, 13), [wrapped.get(m, m) for m in MANUSCRIPT_METHODS], fontsize=9)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.grid(axis="y", color="#e3e3e3", linewidth=.65)
        positive_log(ax, values)
        if values and min(values) > 0:
            ax.set_ylim(min(values) / 1.28, max(values) * 1.28)
        fig.legend(handles=handles, ncols=6, frameon=False, loc="outside lower center")
        save(fig, directory, f"{stem}_{scenario}")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
    for i, scenario in enumerate(SCENARIOS, 1):
        series = [r[field] for r in groups.get((scenario, "Continuous-ECD"), []) if r[field] != ""]
        manuscript_box(ax, series, i, palette["Continuous-ECD"])
    ax.set(xlim=(.5, 4.5), ylabel=ylabel, axisbelow=True)
    ax.set_xticks(range(1, 5), LABELS)
    ax.set_title(METHOD_LABELS["Continuous-ECD"], loc="left", fontweight="bold")
    ax.grid(axis="y", color="#e3e3e3", linewidth=.65)
    save(fig, directory, f"{stem}_ecd_detail")
    plt.close(fig)


def save(fig, directory, stem):
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{stem}.{extension}", dpi=600, bbox_inches="tight")


def positive_log(ax, values):
    if values and min(values) > 0:
        ax.set_yscale("log")


def main():
    args = parser(__doc__).parse_args()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mikulan-computational-benchmark-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    directory = args.output / "figures"
    raw = read_csv(args.output / RAW)
    units = repeated_units(raw)
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    legend = [Patch(color=COLORS[s], label=label) for s, label in zip(SCENARIOS, LABELS)]
    groups = group_rows(units, ("scenario", "method"))
    fields = ("scenario", "subject", "run", "method")
    for field, stem, label in (
        (STAGES[1], "01_inverse_runtime", "Inverse reconstruction (s)"),
        (TOTAL, "02_total_runtime", "Total computational time (s)"),
    ):
        manuscript_runtime(plt, Line2D, groups, units, field, label, directory, stem)
        write_csv(directory / f"{stem}.csv", (*fields, field), units)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), layout="constrained")
    for ax, field, heading in zip(axes, STAGES, STAGE_LABELS):
        for position, scenario in enumerate(SCENARIOS):
            boxplot(ax, [[r[field] for r in units if r["scenario"] == scenario and r[field] != ""]],
                    [position], COLORS[scenario], .55)
        ax.set_xticks(range(4), LABELS, rotation=35, ha="right")
        ax.set(title=heading, ylabel="Wall time (s)")
        positive_log(ax, [row[field] for row in units if row[field] != ""])
        ax.grid(axis="y", alpha=.2)
    write_csv(directory / "03_stage_runtime.csv", (*fields, *STAGES), units)
    save(fig, directory, "03_stage_runtime")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    scatter = []
    markers = ("o", "s", "D", "^", "v", ">", "<", "P", "X", "h", "*", "8")
    for (scenario, method), group in groups.items():
        paired = [r for r in group if r[STAGES[1]] != "" and r["localization_distance_mm"] != ""]
        if not paired:
            continue
        seconds = statistics.median(r[STAGES[1]] for r in paired)
        distance = statistics.median(r["localization_distance_mm"] for r in paired)
        scatter.append(dict(scenario=scenario, method=method, median_inverse_seconds=seconds,
                            median_distance_mm=distance, n_runs=len(paired)))
        ax.scatter(seconds, distance, color=COLORS[scenario], marker=markers[METHODS.index(method)], s=44)
    if scatter and all(r["median_inverse_seconds"] > 0 for r in scatter):
        ax.set_xscale("log")
    ax.set(xlabel="Median inverse reconstruction (s)", ylabel="Median archived-policy distance (mm)")
    ax.grid(alpha=.18)
    ax.legend(handles=legend, ncols=2, frameon=False)
    method_handles = [Line2D([], [], linestyle="none", color="#333333", marker=marker, label=METHOD_LABELS.get(method, method))
                      for method, marker in zip(METHODS, markers)]
    fig.legend(handles=method_handles, loc="outside right center", frameon=False)
    write_csv(directory / "04_distance_runtime.csv",
              ("scenario", "method", "median_inverse_seconds", "median_distance_mm", "n_runs"), scatter)
    save(fig, directory, "04_distance_runtime")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    participants = sorted({r["subject"] for r in raw})
    participant_groups = group_rows(units, ("scenario", "subject"))
    for offset, scenario in enumerate(SCENARIOS):
        series = [[r[TOTAL] for r in participant_groups.get((scenario, subject), []) if r[TOTAL] != ""]
                  for subject in participants]
        positions = [i + (offset - 1.5) * .19 for i in range(len(participants))]
        boxplot(ax, series, positions, COLORS[scenario], .16)
    ax.set_xticks(range(len(participants)), participants)
    ax.set(ylabel="Run-method total computational time (s)", xlabel="Participant")
    positive_log(ax, [row[TOTAL] for row in units if row[TOTAL] != ""])
    ax.grid(axis="y", alpha=.2)
    ax.legend(handles=legend, ncols=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.14))
    write_csv(directory / "05_participant_runtime.csv", (*fields, TOTAL), units)
    save(fig, directory, "05_participant_runtime")
    plt.close(fig)


if __name__ == "__main__":
    main()
