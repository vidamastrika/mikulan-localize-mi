#!/usr/bin/env python3
"""Reproduce the Pydeface estimated-landmark diagnostic for Maskface sub-03."""

import argparse
from pathlib import Path
import sys

from build_report import EXP, load_coverage, load_model, plt, residual_panel
from complete_maskface_e62 import replace_panel
from maskface_scalp_diagnostic import (
    CONFIG, FIGURE_A, LANDMARKS, PARAMETERS, SCALP, SENSOR_AUDIT, T1, VAR,
    draw_fit_review, inspect_inputs, read, write,
)
import mne
from mne.io.constants import FIFF
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    out = parser.parse_args().output_root
    if out.exists():
        raise FileExistsError(out)
    coverage = load_coverage()
    inspect_inputs(coverage)
    scripts = EXP / "scripts"
    sys.path.insert(0, str(scripts))
    from execution import module, validate_mesh

    previous = scripts / "04x_exploratory_alignment.py"
    pydeface = module(previous, "previous_exploratory_alignment")
    icp_path = EXP.parent / "cross_subject_fsaverage/scripts/02_coregister_eeg.py"
    helper = module(icp_path, "maskface_exploratory_icp")
    config = read(CONFIG)
    protocol = config["coregistration"]
    if any(protocol.get(key) != value for key, value in PARAMETERS.items()):
        raise ValueError("Frozen Pydeface alignment settings changed")

    bem_root = VAR / "outputs/08_anatomical_review_bem/bem_run_05"
    bem_manifest = bem_root / "manifest.json"
    bem = read(bem_manifest)
    solution = bem_root / "03_solution_validation.json"
    scalp_staged = Path(bem["scalp"])
    if (bem["status"] != "COMPLETE" or not bem.get("exploratory")
            or coverage.sha(solution) != bem["output_sha256"][solution.name]
            or read(solution)["status"] != "PASS"
            or coverage.sha(scalp_staged) != coverage.sha(SCALP)):
        raise ValueError("Expected the numerically validated exploratory Maskface scalp")

    native = EXP.parent / config["dataset"] / "derivatives/sourcemodelling/sub-03/fwd/sub-03_fwd.fif"
    channels = mne.read_forward_solution(native, verbose=False)["info"]["chs"]
    names = [ch["ch_name"] for ch in channels]
    sensors = np.array([ch["loc"][:3] for ch in channels])
    audited = pd.read_csv(SENSOR_AUDIT).query("subject == 'sub-03'").set_index("channel")
    if (len(names) != 256 or len(set(names)) != 256 or set(names) != set(audited.index)
            or any(ch["kind"] != FIFF.FIFFV_EEG_CH or ch["coord_frame"] != FIFF.FIFFV_COORD_HEAD for ch in channels)
            or not np.allclose(sensors, audited.loc[names, ["x_m", "y_m", "z_m"]], rtol=0, atol=1e-10)):
        raise ValueError("Expected the original 256 sub-03 HEAD-metre sensor positions")

    mri, (mesh,) = load_model(coverage, T1, {"outer_skin": SCALP}, native=False)
    vertices, faces = mesh[1:3]
    scalp = vertices / 1000
    validate_mesh(scalp, faces)
    if not .05 < np.percentile(np.linalg.norm(scalp, axis=1), 95) < .25:
        raise ValueError("Unexpected scalp units")
    anatomy = T1.parent.parent
    talairach = anatomy / "mri/transforms/talairach.xfm"
    fids = mne.coreg.get_mni_fiducials(anatomy.name, subjects_dir=anatomy.parent)
    by_id = {int(f["ident"]): np.asarray(f["r"], dtype=np.float64) for f in fids}
    if set(by_id) != set(LANDMARKS) or any(f["coord_frame"] != FIFF.FIFFV_COORD_MRI for f in fids):
        raise ValueError("Expected three MNE-estimated MRI surface-RAS landmarks")
    fidpoints = np.array([by_id[ident] for ident in LANDMARKS])
    perturbations = [("nominal", fidpoints)]
    for i, name in enumerate(LANDMARKS.values()):
        for j, axis in enumerate("xyz"):
            for shift in (-2, 2):
                points = fidpoints.copy()
                points[i, j] += shift / 1000
                perturbations.append((f"{name}_{axis}_{shift:+d}mm", points))

    cases = []
    transforms = {}
    for label, points in perturbations:
        start = pydeface.initialization(points)
        pydeface.rigid_checks(start)
        matrix, residuals, iterations = helper.icp(
            sensors, scalp, start, protocol["iterations"], protocol["trim_fraction"]
        )
        pydeface.rigid_checks(matrix)
        mapped = helper.apply(matrix, sensors) * 1000
        med, p95 = np.percentile(residuals * 1000, [50, 95])
        passed = bool(med <= protocol["median_limit_mm"] and p95 <= protocol["p95_limit_mm"])
        if label == "nominal":
            nominal, vertex_mm = mapped, residuals * 1000
        shift = np.linalg.norm(mapped - nominal, axis=1)
        cases.append(dict(case=label, median_vertex_mm=med, p95_vertex_mm=p95, numerical_pass=passed,
                          iterations=iterations, rms_shift_mm=np.sqrt(np.mean(shift**2)), max_shift_mm=shift.max()))
        transforms[label] = dict(initial=start.tolist(), refined=matrix.tolist())

    distance, nearest = coverage.triangle_distance(nominal, vertices, faces)
    rows = pd.DataFrame(dict(channel=names, distance_mm=distance, nearest_vertex_mm=vertex_mm)).set_index("channel")
    for j, axis in enumerate("xyz"):
        rows[f"electrode_{axis}_mm"] = nominal[:, j]
        rows[f"nearest_{axis}_mm"] = nearest[:, j]
    median, p95 = np.percentile(distance, [50, 95])
    status = "PASS" if cases[0]["numerical_pass"] else "FAIL"
    result = dict(subject="sub-03", status=status, median_triangle_mm=median, p95_triangle_mm=p95,
                  max_triangle_mm=distance.max(), electrodes_over_20_mm=int(np.sum(distance > 20)),
                  e62_mm=float(rows.at["e62", "distance_mm"]), e248_mm=float(rows.at["e248", "distance_mm"]),
                  median_vertex_mm=cases[0]["median_vertex_mm"], p95_vertex_mm=cases[0]["p95_vertex_mm"])
    out.mkdir(parents=True, exist_ok=False)
    rows.to_csv(out / "residuals_mm.csv", float_format="%.12f")
    pd.DataFrame([result]).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(cases).to_csv(out / "initialization_sensitivity.csv", index=False)
    mne.io.write_fiducials(out / "maskface-estimated-fiducials.fif", fids, coord_frame="mri")
    mne.write_trans(out / "sub-03-head-to-maskface-trans.fif",
                    mne.transforms.Transform("head", "mri", np.array(transforms["nominal"]["refined"])))
    draw_fit_review(out / "whole_fit_review.png", vertices, nominal, nearest)

    def draw(ax):
        residual_panel(ax, coverage, mri, mesh, rows.loc["e62"], "Maskface Average-Seven", "e62")
        ax.set_title(ax.get_title() + f"\nExploratory · numerical {status}", fontsize=10)

    fig, ax = plt.subplots(figsize=(4.2, 4.2), layout="constrained")
    draw(ax)
    fig.savefig(out / "maskface_e62_exploratory.png", dpi=220)
    plt.close(fig)
    bounds = replace_panel(FIGURE_A, out / "figure_A_e62_exploratory.png", draw)
    write(out / "provenance.json", dict(
        assessment="EXPLORATORY_ESTIMATED_UNREVIEWED", model="average_seven_maskface",
        fiducial_method="MNE get_mni_fiducials using existing inverse Talairach affine for initialization only",
        coordinate_frames="HEAD metres to MRI surface RAS metres; residual endpoints in surface RAS mm",
        estimated_landmarks_m={name: by_id[key].tolist() for key, name in LANDMARKS.items()},
        protocol=PARAMETERS, transforms=transforms, figure_replacement_pixel_bounds=bounds,
        input_sha256={str(p.resolve()): coverage.sha(p) for p in
                      (Path(__file__), previous, icp_path, CONFIG, T1, SCALP, native, SENSOR_AUDIT,
                       talairach, FIGURE_A, bem_manifest, solution)},
    ))
    passes = sum(case["numerical_pass"] for case in cases)
    (out / "REPORT.md").write_text(
        "# Exploratory Maskface alignment · sub-03\n\n"
        "This repeats the Pydeface diagnostic protocol for Maskface. MNE estimated three MRI landmarks "
        "from the existing FreeSurfer Talairach transform. These initialized rigid rotation and translation "
        "for the original 256 sensors. The nominal 40-iteration maximum, 15% trimmed ICP was followed by "
        "18 independent ±2 mm initialization perturbations. No scaling or EEG source reconstruction was used.\n\n"
        f"The nearest-vertex criterion was **{status}** (median {result['median_vertex_mm']:.2f} mm, "
        f"p95 {result['p95_vertex_mm']:.2f} mm). {passes}/19 initializations passed. The exact triangle "
        f"distances had median {median:.2f} mm, p95 {p95:.2f} mm, maximum {distance.max():.2f} mm and "
        f"{result['electrodes_over_20_mm']} electrodes over 20 mm. The e62 distance was "
        f"**{result['e62_mm']:.2f} mm** and e248 was **{result['e248_mm']:.2f} mm**.\n\n"
        "The combined figure is an exploratory copy. Its top-right panel is the only replacement. "
        "The original Figure A and all approval records remain unchanged. The distances describe "
        "electrode-to-scalp mismatch. See [endpoints](residuals_mm.csv), [sensitivity](initialization_sensitivity.csv) "
        "and [transform provenance](provenance.json).\n"
    )
    print(pd.Series(result).to_string())
    print(f"{passes}/19 initializations passed · {out}")


if __name__ == "__main__":
    main()
