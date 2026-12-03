#!/usr/bin/env python3
"""Review and fit the sub-03 Maskface scalp diagnostic without a BEM forward."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil

from build_report import EXP, HERE, SURFACE_REVIEW, load_coverage, load_model, plt, residual_panel, save_component
from complete_maskface_e62 import replace_panel
import mne
from mne.io.constants import FIFF
import numpy as np
import pandas as pd

VAR = EXP / "maskface_template"
BEM_REVIEW = VAR / "outputs/08_anatomical_review_bem/review_run_01"
MODEL = VAR / "outputs/05_freesurfer/run_07"
T1 = MODEL / "subjects/average_seven_maskface/mri/T1.mgz"
SCALP = MODEL / "watershed_surfaces/average_seven_maskface_outer_skin_surface"
SENSOR_DIR = EXP / "diagnostics/01_eeg_alignment/run_01"
SENSOR_AUDIT = SENSOR_DIR / "02_recovered_sensors.csv"
CONFIG = EXP / "config/experiment.json"
ICP = EXP.parent / "cross_subject_fsaverage/scripts/02_coregister_eeg.py"
FIGURE_A = HERE / "run_01/figure_A_e62.png"
LANDMARKS = {1: "LPA", 2: "NAS", 3: "RPA"}
PARAMETERS = {"iterations": 40, "trim_fraction": .15, "median_limit_mm": 10,
              "p95_limit_mm": 20, "scaling": False}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def inspect_inputs(coverage):
    manifest = read(SURFACE_REVIEW / "manifest.json")
    if manifest["status"] != "COMPLETE":
        raise ValueError("Maskface surface diagnostics are incomplete")
    for path in (T1, SCALP):
        if coverage.sha(path) != manifest["input_sha256"].get(str(path.resolve())):
            raise ValueError(f"MRI or scalp differs from the completed review: {path}")
    return {str(path.resolve()): coverage.sha(path) for path in (T1, SCALP)}


def decision(record, status, label):
    if record.get("status") != status or not all(
            str(record.get(key, "")).strip() for key in ("reviewer", "reviewer_notes")):
        raise ValueError(f"{label} is pending. A reviewer must record the decision and rationale.")


def prepare(args, coverage):
    inputs = inspect_inputs(coverage)
    surface_manifest = read(SURFACE_REVIEW / "manifest.json")
    geometry = SURFACE_REVIEW / "04_geometry_screens.json"
    geometry_rows = [r for r in read(geometry) if r["model"] == "maskface_baseline"]
    anatomy_manifest = read(BEM_REVIEW / "manifest.json")
    if anatomy_manifest["status"] != "COMPLETE":
        raise ValueError("Stage 08 anatomical overlays are incomplete")
    if surface_manifest["output_sha256"].get(geometry.name) != coverage.sha(geometry):
        raise ValueError("Maskface geometry screen checksum mismatch")
    skull_hashes = {}
    for layer in ("inner_skull", "outer_skull"):
        path = SCALP.with_name(f"average_seven_maskface_{layer}_surface").resolve()
        digest = coverage.sha(path)
        if surface_manifest["input_sha256"].get(str(path)) != digest:
            raise ValueError(f"Maskface {layer} differs from the completed geometry review")
        skull_hashes[str(path)] = digest
    views = {}
    for name in ("vault", "left_lateral", "right_lateral", "face_orbits", "inferior_skull_base"):
        source = BEM_REVIEW / "figures" / f"maskface_baseline_{name}.png"
        expected = anatomy_manifest["output_sha256"].get(str(source.relative_to(BEM_REVIEW)))
        if coverage.sha(source) != expected:
            raise ValueError(f"Anatomy review figure checksum mismatch: {source}")
        views[source] = expected

    config = read(CONFIG)
    dataset = EXP.parent / config["dataset"]
    alignment_manifest = read(SENSOR_DIR / "manifest.json")
    sidecars = {}
    for subject in config["participants"]:
        (path,) = [Path(p) for p in alignment_manifest["input_sha256"]
                   if Path(p).name == f"{subject}_task-seegstim_coordsystem.json"]
        if coverage.sha(path) != alignment_manifest["input_sha256"][str(path)]:
            raise ValueError(f"Landmark sidecar differs from alignment audit: {path}")
        sidecars[subject] = read(path)["AnatomicalLandmarkCoordinates"]
    identical = all(value == sidecars["sub-03"] for value in sidecars.values())
    native = dataset / "derivatives/sourcemodelling/sub-03/fwd/sub-03_fwd.fif"
    if coverage.sha(native) != alignment_manifest["input_sha256"].get(str(native.resolve())):
        raise ValueError("Sub-03 forward differs from the prior sensor audit")

    out = args.output_root
    out.mkdir(parents=True, exist_ok=False)
    (out / "anatomy_views").mkdir()
    for source in views:
        shutil.copyfile(source, out / "anatomy_views" / source.name)
    gui_subject = out / "landmark_subjects/average_seven_maskface"
    (gui_subject / "bem").mkdir(parents=True)
    (gui_subject / "mri").symlink_to(T1.parent.resolve(), target_is_directory=True)
    (gui_subject / "bem/outer_skin.surf").symlink_to(SCALP.resolve())
    write(out / "geometry_evidence.json", geometry_rows)
    write(out / "input_audit.json", dict(
        input_sha256=inputs, native_forward=str(native.resolve()), native_forward_sha256=coverage.sha(native),
        sensor_audit_sha256=coverage.sha(SENSOR_AUDIT), geometry_evidence_sha256=coverage.sha(geometry),
        skull_review_input_sha256=skull_hashes,
        review_views_sha256={p.name: h for p, h in views.items()},
        landmark_sidecars_identical_across_participants=identical,
        landmark_sidecars=sidecars,
    ))
    write(out / "scalp_review.json", dict(
        status="PENDING", reviewer="", reviewer_notes="", input_sha256=inputs,
        scope="MRI-to-scalp correspondence for exploratory rigid alignment only",
    ))
    write(out / "fiducial_identification_pending.json", dict(
        status="PENDING", source_mri=str(T1.resolve()), source_mri_sha256=coverage.sha(T1),
        coordinate_frame="FreeSurfer MRI surface RAS", units="m",
        landmarks=[dict(name=name, coordinates=None, identification_method="manual MRI and scalp inspection",
                        review_status="PENDING", reviewer_notes="") for name in LANDMARKS.values()],
    ))
    shutil.copyfile(HERE / "MASKFACE_SCALP_REVIEW.md", out / "REPORT.md")
    print(out)


def read_landmarks(path, mri):
    points, coordinate_frame = mne.io.read_fiducials(path)
    coordinates = {int(point["ident"]): np.array(point["r"], dtype=float) for point in points}
    xyz = np.array([coordinates[k] for k in LANDMARKS]) if set(coordinates) == set(LANDMARKS) else np.empty((0, 3))
    if (int(coordinate_frame) != FIFF.FIFFV_COORD_MRI or len(points) != 3
            or any(int(point["coord_frame"]) != FIFF.FIFFV_COORD_MRI for point in points)
            or xyz.shape != (3, 3) or not np.isfinite(xyz).all()
            or np.max(np.abs(xyz)) >= .25 or np.linalg.matrix_rank(xyz[1:] - xyz[0]) != 2):
        raise ValueError("Expected exactly three distinct noncollinear MRI surface-RAS landmarks in metres")
    _, in_fov = mri.sample(xyz * 1000)
    if not in_fov.all():
        raise ValueError("A landmark is outside the Maskface MRI field of view")
    return coordinates


def capture(args, coverage):
    inputs = inspect_inputs(coverage)
    mri, meshes = load_model(coverage, T1, {"outer_skin": SCALP}, native=False)
    coordinates = read_landmarks(args.fiducials, mri)
    args.output_root.mkdir(parents=True, exist_ok=False)
    out = args.output_root
    fiducial_file = out / "maskface-fiducials.fif"
    shutil.copyfile(args.fiducials, fiducial_file)
    fig, axes = plt.subplots(3, 3, figsize=(10, 10), layout="constrained")
    for pane, (ident, label) in zip(axes, LANDMARKS.items(), strict=True):
        point = coordinates[ident] * 1000
        for axis, ax in enumerate(pane):
            u, v = [i for i in range(3) if i != axis]
            limits = [point[u] - 35, point[u] + 35, point[v] - 35, point[v] + 35]
            view = ("Sagittal", "Coronal", "Axial")[axis]
            coverage.helper.draw_slice(ax, mri, meshes, axis, point[axis], limits, f"{label} · {view}")
            ax.scatter(point[u], point[v], c="magenta", marker="+", s=100)
    fig.suptitle("Maskface T1 · candidate MRI fiducials · manual review required")
    fig.savefig(out / "fiducial_review.png", dpi=160)
    plt.close(fig)
    write(out / "fiducial_review.json", dict(
        status="PENDING", reviewer="", reviewer_notes="", source_mri=str(T1.resolve()),
        input_sha256=inputs, fiducials_sha256=coverage.sha(fiducial_file),
        coordinate_frame="FreeSurfer MRI surface RAS", units="m",
        landmarks=[dict(name=label, coordinates=coordinates[ident].tolist(),
                        identification_method="manual MRI and scalp inspection",
                        review_status="PENDING", reviewer_notes="") for ident, label in LANDMARKS.items()],
    ))
    print(out)


def fit(args, coverage):
    inputs = inspect_inputs(coverage)
    audit = read(args.review_root / "input_audit.json")
    scalp_review = read(args.review_root / "scalp_review.json")
    fid_path = args.fiducial_root / "maskface-fiducials.fif"
    fid_review_path = args.fiducial_root / "fiducial_review.json"
    decision(scalp_review, "APPROVED_FOR_SCALP_DIAGNOSTIC", "Scalp correspondence review")
    if not fid_path.is_file() or not fid_review_path.is_file():
        raise ValueError("Reviewed Maskface fiducials are missing. Run capture after manual placement.")
    fid_review = read(fid_review_path)
    decision(fid_review, "APPROVED", "MRI fiducial review")
    if any(doc["input_sha256"] != inputs for doc in (audit, scalp_review, fid_review)):
        raise ValueError("Scalp and fiducial reviews must refer to these MRI and scalp inputs")
    if fid_review["fiducials_sha256"] != coverage.sha(fid_path):
        raise ValueError("Fiducial approval does not match the reviewed FIF")
    mri, (mesh,) = load_model(coverage, T1, {"outer_skin": SCALP}, native=False)
    coordinates = read_landmarks(fid_path, mri)
    if (fid_review.get("coordinate_frame") != "FreeSurfer MRI surface RAS"
            or fid_review.get("units") != "m"
            or fid_review.get("source_mri") != str(T1.resolve())):
        raise ValueError("Fiducial report source MRI, frame or units differ from the reviewed input")
    reviewed = {row["name"]: row for row in fid_review["landmarks"]}
    for ident, label in LANDMARKS.items():
        record = reviewed[label]
        if (record["review_status"] != "APPROVED" or not str(record["reviewer_notes"]).strip()
                or record["coordinates"] != coordinates[ident].tolist()):
            raise ValueError(f"Review and approve {label} against the exact FIF coordinates")
    init = np.linalg.inv(mne.transforms.get_ras_to_neuromag_trans(
        coordinates[2], coordinates[1], coordinates[3]
    ))
    native = Path(audit["native_forward"])
    if (coverage.sha(native) != audit["native_forward_sha256"]
            or coverage.sha(SENSOR_AUDIT) != audit["sensor_audit_sha256"]):
        raise ValueError("Sensor provenance differs from the prepared audit")
    channels = mne.read_forward_solution(native, verbose=False)["info"]["chs"]
    names = [ch["ch_name"] for ch in channels]
    saved = pd.read_csv(SENSOR_AUDIT).query("subject == 'sub-03'").set_index("channel")
    xyz = np.array([ch["loc"][:3] for ch in channels])
    if (len(names) != 256 or len(set(names)) != 256 or set(names) != set(saved.index)
            or any(ch["kind"] != FIFF.FIFFV_EEG_CH or ch["coord_frame"] != FIFF.FIFFV_COORD_HEAD for ch in channels)
            or not np.allclose(xyz, saved.loc[names, ["x_m", "y_m", "z_m"]], rtol=0, atol=1e-10)):
        raise ValueError("Expected the 256 original sub-03 EEG locations in HEAD metres")
    protocol = read(CONFIG)["coregistration"]
    if any(protocol.get(key) != value for key, value in PARAMETERS.items()):
        raise ValueError("Frozen alignment settings changed")
    spec = importlib.util.spec_from_file_location("prior_rigid_icp", ICP)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    vertices, faces = mesh[1:3]
    matrix, vertex_m, iterations = helper.icp(
        xyz, vertices / 1000, init, PARAMETERS["iterations"], PARAMETERS["trim_fraction"]
    )
    rotation = matrix[:3, :3]
    if (not np.isfinite(matrix).all() or not np.isfinite(vertex_m).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7)
            or not np.allclose(matrix[3], [0, 0, 0, 1])):
        raise ValueError("ICP did not produce a proper rigid transform")
    electrodes = coverage.apply(matrix, xyz) * 1000
    distance, nearest = coverage.triangle_distance(electrodes, vertices, faces)
    vertex_mm = vertex_m * 1000
    vertex_median, vertex_p95 = np.percentile(vertex_mm, [50, 95])
    passed = vertex_median <= PARAMETERS["median_limit_mm"] and vertex_p95 <= PARAMETERS["p95_limit_mm"]
    data = dict(subject="sub-03", channel=names, distance_mm=distance, nearest_vertex_mm=vertex_mm)
    for i, axis in enumerate("xyz"):
        data[f"electrode_{axis}_mm"] = electrodes[:, i]
        data[f"nearest_{axis}_mm"] = nearest[:, i]
    table = pd.DataFrame(data).set_index("channel")
    median, p95 = np.percentile(distance, [50, 95])
    stats = dict(subject="sub-03", electrodes=len(names), status="PASS" if passed else "FAIL",
                 median_mm=median, p95_mm=p95, max_mm=distance.max(),
                 electrodes_over_20_mm=int((distance > 20).sum()),
                 e62_mm=float(table.at["e62", "distance_mm"]),
                 e248_mm=float(table.at["e248", "distance_mm"]),
                 gate_nearest_vertex_median_mm=vertex_median, gate_nearest_vertex_p95_mm=vertex_p95)

    out = args.output_root
    out.mkdir(parents=True, exist_ok=False)
    transform_file = out / "sub-03-head-to-maskface-trans.fif"
    mne.write_trans(transform_file, mne.transforms.Transform("head", "mri", matrix))
    table.to_csv(out / "residuals_mm.csv", float_format="%.12f")
    pd.DataFrame([stats]).to_csv(out / "summary.csv", index=False, float_format="%.9f")
    write(out / "transform_provenance.json", dict(
        status=stats["status"], coordinate_frame="HEAD metres to MRI surface RAS metres",
        initial_head_to_mri=init.tolist(), final_head_to_mri=matrix.tolist(),
        iterations=iterations, protocol=PARAMETERS, statistics=stats,
        input_sha256={str(p.resolve()): coverage.sha(p) for p in
                      (T1, SCALP, native, SENSOR_AUDIT, CONFIG, ICP, fid_path, fid_review_path,
                       args.review_root / "input_audit.json", args.review_root / "scalp_review.json",
                       Path(__file__), FIGURE_A)},
        output_sha256={p.name: coverage.sha(p) for p in
                       (transform_file, out / "residuals_mm.csv", out / "summary.csv")},
    ))
    draw_fit_review(out / "whole_fit_review.png", vertices, electrodes, nearest)
    if passed:
        save_component(out / "maskface_e62_review.png", residual_panel, coverage, mri, mesh,
                       table.loc["e62"], "Maskface Average-Seven", "e62")
        write(out / "comparison_review.json", dict(
            status="PENDING", reviewer="", reviewer_notes="",
            fit_provenance_sha256=coverage.sha(out / "transform_provenance.json"),
            review_images_sha256={name: coverage.sha(out / name) for name in
                                  ("whole_fit_review.png", "maskface_e62_review.png")},
        ))
    (out / "REPORT.md").write_text(
        f"# Sub-03 Maskface exploratory scalp fit · {stats['status']}\n\n"
        f"Nearest-vertex gate median {vertex_median:.2f} mm and p95 {vertex_p95:.2f} mm. "
        f"Exact scalp triangle distances have median {median:.2f} mm, p95 {p95:.2f} mm and "
        f"maximum {distance.max():.2f} mm. {stats['electrodes_over_20_mm']} electrodes exceed 20 mm. "
        f"e62 is {stats['e62_mm']:.2f} mm and e248 is {stats['e248_mm']:.2f} mm.\n\n"
        "The fit used all 256 original HEAD locations, initialized from reviewed MRI landmarks, "
        "then refined by rigid trimmed ICP. See the provenance JSON for both transforms. "
        "These are scalp separations from one exploratory fit. Three-layer BEM approval is separate.\n\n"
        + ("Review both fit images and record the decision before rendering Figure A.\n" if passed
           else "The numerical gate failed. The original Figure A remains in place.\n")
    )
    print(f"{stats['status']} · {out}")


def draw_fit_review(path, vertices, electrodes, nearest):
    from matplotlib.collections import LineCollection

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for ax, (u, v), title in zip(axes, ((1, 2), (0, 2), (0, 1)),
                                 ("Sagittal projection", "Coronal projection", "Axial projection"), strict=True):
        ax.scatter(vertices[:, u], vertices[:, v], s=1, c="#1d9fa4", alpha=.25, label="Scalp vertices")
        ax.add_collection(LineCollection(np.stack((electrodes[:, [u, v]], nearest[:, [u, v]]), axis=1),
                                         colors="magenta", alpha=.3, linewidths=.7))
        ax.scatter(electrodes[:, u], electrodes[:, v], s=5, c="magenta", label="Electrodes")
        ax.set(xlabel=f"{'RAS'[u]} (mm)", ylabel=f"{'RAS'[v]} (mm)", title=title, aspect="equal")
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("Sub-03 Maskface · aligned 256 EEG sensors and closest scalp points")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def render(args, coverage):
    root = args.fit_root
    provenance = read(root / "transform_provenance.json")
    if provenance["status"] != "PASS":
        raise ValueError("The fit failed the numerical gate. Figure A remains unchanged.")
    review = read(root / "comparison_review.json")
    decision(review, "APPROVED_FOR_COMPARISON", "Whole-fit visual review")
    if review["fit_provenance_sha256"] != coverage.sha(root / "transform_provenance.json"):
        raise ValueError("The visual review does not match this fit")
    for name in ("whole_fit_review.png", "maskface_e62_review.png"):
        if coverage.sha(root / name) != review["review_images_sha256"][name]:
            raise ValueError(f"Visual review image changed: {name}")
    for filename in ("residuals_mm.csv", "summary.csv", "sub-03-head-to-maskface-trans.fif"):
        if coverage.sha(root / filename) != provenance["output_sha256"][filename]:
            raise ValueError(f"Fit output changed: {filename}")
    for path in (T1, SCALP, FIGURE_A):
        if coverage.sha(path) != provenance["input_sha256"][str(path.resolve())]:
            raise ValueError(f"Rendering source changed: {path}")
    out = root / "approved_comparison"
    out.mkdir(exist_ok=False)
    mri, (mesh,) = load_model(coverage, T1, {"outer_skin": SCALP}, native=False)
    table = pd.read_csv(root / "residuals_mm.csv").set_index("channel")
    panel = (coverage, mri, mesh, table.loc["e62"], "Maskface Average-Seven", "e62")
    save_component(out / "maskface_e62.png", residual_panel, *panel)
    figure = out / "figure_A_e62.png"
    bounds = replace_panel(FIGURE_A, figure, lambda ax: residual_panel(ax, *panel))
    write(out / "figure_provenance.json", dict(
        replacement_pixel_bounds=bounds, original_sha256=coverage.sha(FIGURE_A),
        output_sha256=coverage.sha(figure), visual_review_sha256=coverage.sha(root / "comparison_review.json"),
    ))
    (out / "REPORT.md").write_text(
        "# Figure A · reviewed Maskface scalp diagnostic\n\n"
        f"Maskface sub-03 e62 residual is **{table.at['e62', 'distance_mm']:.2f} mm**. "
        "The rigid fit passed the frozen numerical criterion and the whole-fit visual review. "
        "Only the top-right panel was replaced. The comparison concerns electrode-to-scalp geometry. "
        "Three-layer forward-model approval remains a separate decision.\n"
    )
    print(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, handler, options in (
        ("prepare", prepare, ["output-root"]),
        ("capture", capture, ["fiducials", "output-root"]),
        ("fit", fit, ["review-root", "fiducial-root", "output-root"]),
        ("render", render, ["fit-root"]),
    ):
        stage = sub.add_parser(name)
        stage.set_defaults(handler=handler)
        for option in options:
            stage.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    args.handler(args, load_coverage())


if __name__ == "__main__":
    main()
