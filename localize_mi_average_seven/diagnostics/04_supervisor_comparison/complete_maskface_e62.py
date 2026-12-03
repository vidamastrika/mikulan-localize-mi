#!/usr/bin/env python3
"""Replace only Figure A's Maskface panel after the approved rigid fit passes."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from mne.io.constants import FIFF
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from build_report import EXP, HERE, load_coverage, load_model, residual_panel, save_component


def read_json(path):
    return json.loads(path.read_text())


def verify(path, manifest, sha):
    path = path.resolve()
    digest = sha(path)
    if manifest.get(str(path)) != digest:
        raise ValueError(f"Missing or mismatched checksum for {path}")
    return digest


def replace_panel(original, output, draw):
    """Render the original panel geometry and copy only its top-right rectangle."""
    with Image.open(original) as src:
        base = src.convert("RGBA")
    dpi = 220
    if base.size != (3080, 1760):
        raise ValueError("Expected the original 3080 × 1760 Figure A export")
    fig, axes = plt.subplots(2, 4, figsize=(14, 8), dpi=dpi)
    fig.subplots_adjust(left=.075, right=.985, top=.86, bottom=.09, wspace=.07, hspace=.32)
    target = axes[0, 3]
    for ax in axes.flat:
        if ax is not target:
            ax.set_visible(False)
    draw(target)
    fig.canvas.draw()
    panel = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
    x0, y0, x1, y1 = target.get_position(original=True).extents
    width, height = base.size
    bounds = (int((x0 - .006) * width), int((1 - y1 - .065) * height),
              min(width, int((x1 + .006) * width)), int((1 - y0 + .008) * height))
    base.paste(panel.crop(bounds), bounds[:2])
    base.save(output, dpi=(dpi, dpi))
    plt.close(fig)
    return bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bem-root", type=Path, required=True)
    parser.add_argument("--alignment-root", type=Path, required=True,
                        help="Completed Stage 08 rigid comparison directory")
    parser.add_argument("--fiducial-review", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output_root}")

    coverage = load_coverage()
    sha = coverage.sha
    bem_path = args.bem_root / "manifest.json"
    bem = read_json(bem_path)
    if (bem.get("status") != "COMPLETE" or bem.get("subject") != "average_seven_maskface"
            or bem.get("stage") != "08_BEM_AND_SOURCES"
            or bem.get("anatomical_approval", {}).get("decision") != "APPROVED_FOR_BEM_CONSTRUCTION"):
        raise ValueError("Maskface anatomy approval and a completed approved BEM are required")

    run_path = args.alignment_root / "manifest.json"
    run = read_json(run_path)
    if run.get("status") != "COMPLETE" or run.get("stage") != "08_RIGID_EEG_ALIGNMENT":
        raise ValueError("Expected a completed Stage 08 rigid alignment")
    verify(bem_path, run["input_sha256"], sha)
    arm = args.alignment_root / "maskface_baseline"
    manifest_path = arm / "02_coregistration_manifest.json"
    if run["output_sha256"].get(str(manifest_path.relative_to(args.alignment_root))) != sha(manifest_path):
        raise ValueError("Coregistration manifest does not match the completed run")
    manifest = read_json(manifest_path)
    expected = {"iterations": 40, "trim_fraction": .15, "median_limit_mm": 10, "p95_limit_mm": 20, "scaling": False}
    protocol = manifest["configuration"]["coregistration"]
    if manifest.get("arm") != "average_seven" or any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError("Alignment does not use the frozen rigid ICP protocol")

    checksums = manifest["input_sha256"]
    ledger = arm / "01_alignment.csv"
    verify(ledger, checksums, sha)
    rows = pd.read_csv(ledger).set_index("test_subject")
    row = rows.loc["sub-03"]
    median_limit, p95_limit = expected["median_limit_mm"], expected["p95_limit_mm"]
    if row.status != "PASS_NUMERICAL_REVIEW_REQUIRED" or not (
            row.median_mm <= median_limit and row.p95_mm <= p95_limit):
        parser.exit(2, f"Sub-03 Maskface alignment gate failed. Median {row.median_mm:.3f} mm, "
                       f"p95 {row.p95_mm:.3f} mm. Figure A was preserved.\n")

    transform_path = Path(row["transform"])
    native = Path(row["native_forward"])
    scalp = Path(bem["scalp"])
    t1 = scalp.parent.parent / "mri/T1.mgz"
    fiducials = Path(manifest["anatomy"]["fiducials"])
    for path in (transform_path, native, scalp, fiducials):
        verify(path, checksums, sha)
    verify(args.fiducial_review, run["input_sha256"], sha)
    fiducial_review = read_json(args.fiducial_review)
    if (fiducial_review.get("decision") != "APPROVED"
            or not str(fiducial_review.get("reviewer", "")).strip()
            or fiducial_review.get("fiducials_sha256") != sha(fiducials)
            or fiducial_review.get("bem_manifest_sha256") != sha(bem_path)):
        raise ValueError("Expected an independent fiducial approval for the fitted inputs")
    approval = bem["anatomical_approval"]["input_sha256"]
    if sha(t1) not in approval.values() or sha(scalp) not in approval.values():
        raise ValueError("Staged MRI/scalp differs from the anatomically reviewed inputs")

    trans = mne.read_trans(transform_path, verbose=False)
    matrix = trans["trans"]
    rotation = matrix[:3, :3]
    if (trans["from"] != FIFF.FIFFV_COORD_HEAD or trans["to"] != FIFF.FIFFV_COORD_MRI
            or not np.isfinite(matrix).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
            or not np.allclose(matrix[3], [0, 0, 0, 1])):
        raise ValueError("Expected a proper rigid HEAD-to-MRI transform")

    channels = mne.read_forward_solution(native, verbose=False)["info"]["chs"]
    names = [ch["ch_name"] for ch in channels]
    sensor_path = EXP / "diagnostics/01_eeg_alignment/run_01/02_recovered_sensors.csv"
    saved = pd.read_csv(sensor_path).query("subject == 'sub-03'").set_index("channel")
    xyz = np.array([ch["loc"][:3] for ch in channels])
    if (len(names) != 256 or len(set(names)) != 256 or set(names) != set(saved.index)
            or any(ch["kind"] != FIFF.FIFFV_EEG_CH or ch["coord_frame"] != FIFF.FIFFV_COORD_HEAD
                   for ch in channels)
            or not np.allclose(xyz, saved.loc[names, ["x_m", "y_m", "z_m"]], rtol=0, atol=1e-10)):
        raise ValueError("Sensor coordinates differ from the original comparison")
    electrode = coverage.apply(matrix, xyz) * 1000
    mri, (mesh,) = load_model(coverage, t1, {"outer_skin": scalp}, native=False)
    vertices, faces = mesh[1:3]
    vertex_stats = np.percentile(cKDTree(vertices).query(electrode)[0], [50, 95])
    if not np.allclose(vertex_stats, [row.median_mm, row.p95_mm], atol=1e-3, rtol=0):
        raise ValueError("Recomputed nearest-vertex statistics do not match the fit ledger")
    if (vertex_stats > [median_limit, p95_limit]).any():
        raise ValueError("Saved transform fails the numerical gate on recomputation")
    distance, closest = coverage.triangle_distance(electrode, vertices, faces)
    triangle_stats = np.percentile(distance, [50, 95])
    data = {"channel": names, "distance_mm": distance}
    for i, axis in enumerate("xyz"):
        data[f"electrode_{axis}_mm"] = electrode[:, i]
        data[f"nearest_{axis}_mm"] = closest[:, i]
    residuals = pd.DataFrame(data).set_index("channel")
    e62 = residuals.loc["e62"]

    out = args.output_root
    out.mkdir(parents=True, exist_ok=False)
    original = HERE / "run_01/figure_A_e62.png"
    panel_args = (coverage, mri, mesh, e62, "Maskface Average-Seven", "e62")
    bounds = replace_panel(original, out / "figure_A_e62.png",
                           lambda ax: residual_panel(ax, *panel_args))
    save_component(out / "maskface_e62.png", residual_panel, *panel_args)
    residuals.to_csv(out / "residuals_mm.csv", float_format="%.9f")
    metadata = dict(
        subject="sub-03", electrode="e62", coordinate_frame="MRI surface RAS mm",
        electrode_mm=electrode[names.index("e62")].tolist(),
        closest_scalp_mm=closest[names.index("e62")].tolist(), residual_mm=float(e62.distance_mm),
        nearest_triangle_mm=dict(median=triangle_stats[0], p95=triangle_stats[1]),
        nearest_vertex_mm=dict(median=vertex_stats[0], p95=vertex_stats[1]),
        protocol=expected, head_to_mri_transform_m=matrix.tolist(), replacement_pixel_bounds=bounds,
        input_sha256={str(p.resolve()): sha(p) for p in
                      (original, t1, scalp, native, sensor_path, fiducials, transform_path,
                       bem_path, run_path, manifest_path, ledger, args.fiducial_review)},
    )
    (out / "transform_and_statistics.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "REPORT.md").write_text(
        "# Maskface Average-Seven · sub-03 e62\n\n"
        f"Electrode in surface RAS mm {metadata['electrode_mm']}. Closest scalp point "
        f"{metadata['closest_scalp_mm']}. Euclidean residual **{e62.distance_mm:.2f} mm**.\n\n"
        f"Across 256 electrodes, exact triangle residual median and p95 were "
        f"{triangle_stats[0]:.2f} and {triangle_stats[1]:.2f} mm. The separate nearest-vertex "
        f"acceptance statistics were {vertex_stats[0]:.2f} and {vertex_stats[1]:.2f} mm.\n\n"
        "The transform came from the approved Stage 08 rigid alignment. The fit used all 256 "
        "original HEAD coordinates, three reviewed fiducials, up to 40 ICP iterations, "
        "15% trimming and no scaling. This figure reports electrode geometry. See the "
        "alignment run for its independent visual review status. Only the top-right rectangle "
        "of Figure A was replaced.\n\n"
        "See [all residuals](residuals_mm.csv) and [transform provenance](transform_and_statistics.json).\n"
    )
    print(out)


if __name__ == "__main__":
    main()
