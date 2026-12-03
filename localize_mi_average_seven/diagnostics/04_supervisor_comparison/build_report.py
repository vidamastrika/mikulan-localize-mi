#!/usr/bin/env python3
"""Render matched supervisor panels from existing Average-Seven diagnostic inputs."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
COVERAGE = HERE.parent / "03_anatomical_coverage"
SCALP = HERE.parent / "02_scalp_geometry" / "run_02"
SURFACE_REVIEW = EXP / "maskface_template/outputs/07_surface_diagnostics/run_01"
LAYERS = {"inner_skull": "red", "outer_skull": "yellow", "outer_skin": "cyan"}
VIEWS = {
    "e62": ("A", "Supported left-cranial example", "Vault context", 0),
    "e248": ("B", "Facial / low-support example", "Face / orbit context", 45),
}


def load_coverage():
    sys.path.insert(0, str(COVERAGE))
    spec = importlib.util.spec_from_file_location("prior_coverage", COVERAGE / "diagnose.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked(path, expected, hashes, coverage):
    digest = coverage.sha(path)
    if expected.get(str(path.resolve())) != digest:
        raise ValueError(f"Input does not match the completed audit: {path}")
    hashes[str(path)] = digest
    return path


def load_model(coverage, t1, paths, native):
    image = coverage.nib.load(t1)
    meshes = []
    for layer, path in paths.items():
        vertices, faces, meta = coverage.helper.load_mesh(path)
        if native:
            bridge, scanner, size = coverage.helper.native_bridge(meta)
            if tuple(size) != image.shape or not np.allclose(scanner, image.affine, atol=1e-3):
                raise ValueError(f"Native MRI and surface geometry differ: {path}")
        else:
            bridge = image.affine @ np.linalg.inv(image.header.get_vox2ras_tkr())
        meshes.append((layer, vertices, faces, LAYERS[layer]))
    return coverage.helper.MRI(t1, bridge), meshes


def residual_panel(ax, coverage, mri, scalp, row, label, channel):
    p = row[[f"electrode_{axis}_mm" for axis in "xyz"]].to_numpy(float)
    q = row[[f"nearest_{axis}_mm" for axis in "xyz"]].to_numpy(float)
    distance = np.linalg.norm(p - q)
    if not np.isclose(distance, row.distance_mm, rtol=0, atol=1e-8):
        raise ValueError(f"Endpoint and recorded distance disagree: {label} {channel}")
    coverage.plane_panel(ax, mri, [scalp], q, coverage.frame(p - q),
                         [-65, 75, -65, 65], "", p, q)
    ax.images[0].set_cmap(plt.get_cmap("gray").with_extremes(bad="black"))
    ax.set_facecolor("black")
    ax.set_title(f"{label}\n{channel} · {distance:.1f} mm", fontsize=11)
    ax.set_axis_off()


def anatomy_panel(ax, coverage, mri, meshes, anchor, anterior_offset, label, context):
    scanner_mri = coverage.helper.MRI(mri.path, np.eye(4))
    scanner_meshes = [(name, coverage.apply(mri.bridge, v), f, color)
                      for name, v, f, color in meshes]
    x, y, z = anchor
    limits = [x - 105, x + 105, z - 100, z + 100]
    coverage.helper.draw_slice(ax, scanner_mri, scanner_meshes, 1, y + anterior_offset,
                               limits, "")
    ax.set_facecolor("black")
    ax.set_title(f"{label}\n{context} · coronal", fontsize=11)
    ax.set_axis_off()


def save_component(path, draw, *args):
    fig, ax = plt.subplots(figsize=(4.2, 4.2), layout="constrained")
    draw(ax, *args)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=HERE / "run_01")
    parser.add_argument("--fsaverage", type=Path, default=Path.home() / "mne_data/MNE-fsaverage-data/fsaverage")
    args = parser.parse_args()
    out = args.output_root
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")

    coverage = load_coverage()
    anatomy = json.loads((SURFACE_REVIEW / "manifest.json").read_text())
    prior = json.loads((COVERAGE / "run_01/validation_manifest.json").read_text())
    if anatomy["status"] != "COMPLETE" or prior["status"] != "COMPLETE":
        raise ValueError("The existing anatomy and electrode audits must be complete")
    hashes = {}
    ledger = checked(SCALP / "08_electrode_signed_distances.csv",
                     prior["input_sha256"], hashes, coverage)
    rows = pd.read_csv(ledger)
    rows = rows.loc[rows.subject.eq("sub-03") & rows.channel.isin(VIEWS)]
    rows = rows.set_index(["model", "channel"])
    if not rows.index.is_unique:
        raise ValueError("Expected one saved residual per model and electrode")

    dataset = EXP.parent / "data/Localize-MI"
    native = dataset / "derivatives/sourcemodelling/sub-03/anat"
    pydeface = EXP / "work/freesurfer/average_seven"
    maskface = EXP / "maskface_template/outputs/05_freesurfer/run_07"
    models = [
        ("average_seven", "Pydeface Average-Seven", "pydeface_average_seven",
         pydeface / "mri/T1.mgz", {k: pydeface / "bem" / f"{k}.surf" for k in LAYERS}),
        ("native", "Native sub-03", "sub-03", dataset / "sub-03/anat/sub-03_T1w.nii",
         {k: native / f"sub-03_{k}.surf.gii" for k in LAYERS}),
        ("fsaverage", "fsaverage", "fsaverage", args.fsaverage / "mri/T1.mgz",
         {k: args.fsaverage / "bem" / f"{k}.surf" for k in LAYERS}),
        ("maskface", "Maskface Average-Seven", "maskface_baseline",
         maskface / "subjects/average_seven_maskface/mri/T1.mgz",
         {k: maskface / "watershed_surfaces" / f"average_seven_maskface_{k}_surface" for k in LAYERS}),
    ]
    model_data = {}
    for key, _, anchor_key, t1, paths in models:
        for path in (t1, *paths.values()):
            checked(path, anatomy["input_sha256"], hashes, coverage)
        if key != "maskface":
            for path in (t1, paths["outer_skin"]):
                checked(path, prior["input_sha256"], hashes, coverage)
        mri, meshes = load_model(coverage, t1, paths, key == "native")
        model_data[key] = mri, meshes, anatomy["region_anchors_scanner_ras_mm"][anchor_key]

    components = out / "components"
    components.mkdir(parents=True, exist_ok=False)
    summary = []
    for channel, (letter, example, context, offset) in VIEWS.items():
        fig, axes = plt.subplots(2, 4, figsize=(14, 8))
        fig.subplots_adjust(left=.075, right=.985, top=.86, bottom=.09, wspace=.07, hspace=.32)
        fig.suptitle(f"Figure {letter} · sub-03 {channel} · {example}", fontsize=17)
        fig.text(.024, .69, "Electrode mismatch", rotation=90, va="center", fontsize=11)
        fig.text(.024, .29, "BEM surface context", rotation=90, va="center", fontsize=11)
        for col, (key, label, *_) in enumerate(models):
            mri, meshes, anchor = model_data[key]
            residual_ax, anatomy_ax = axes[:, col]
            if key == "maskface":
                residual_ax.set_axis_off()
                residual_ax.set_title(label, fontsize=11)
                residual_ax.text(.5, .5, "Residual unavailable\nSub-03 alignment pending",
                                 ha="center", va="center", color="#505050", fontsize=12)
                distance, status = None, "MISSING_REVIEWED_PARTICIPANT_ALIGNMENT"
            else:
                row = rows.loc[key, channel]
                panel_args = (coverage, mri, meshes[-1], row, label, channel)
                residual_panel(residual_ax, *panel_args)
                save_component(components / f"{channel}_{key}_residual.png", residual_panel, *panel_args)
                distance, status = row.distance_mm, "DISPLAYED"
            panel_args = (coverage, mri, meshes, anchor, offset, label, context)
            anatomy_panel(anatomy_ax, *panel_args)
            save_component(components / f"{channel}_{key}_anatomy.png", anatomy_panel, *panel_args)
            summary.append(dict(subject="sub-03", electrode=channel, model=label,
                                residual_mm=distance, status=status))
        legend = [
            Line2D([], [], color="magenta", marker="o", label="Electrode and residual"),
            Line2D([], [], color="limegreen", marker="o", linestyle="none", label="Nearest scalp point"),
            Line2D([], [], color="deepskyblue", label="Scalp"),
            Line2D([], [], color="red", label="Inner skull"),
            Line2D([], [], color="#c2a900", label="Outer skull"),
        ]
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.52, .022),
                   ncols=5, frameon=False)
        fig.savefig(out / f"figure_{letter}_{channel}.png", dpi=220)
        plt.close(fig)
    pd.DataFrame(summary).to_csv(out / "residual_distances.csv", index=False, float_format="%.6f")
    (out / "input_checksums.json").write_text(json.dumps(hashes, indent=2) + "\n")
    (out / "REPORT.md").write_text((HERE / "REPORT_TEMPLATE.md").read_text())
    print(out)


if __name__ == "__main__":
    main()
