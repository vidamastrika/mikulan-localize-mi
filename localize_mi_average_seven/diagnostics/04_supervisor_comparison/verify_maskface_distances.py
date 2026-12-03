#!/usr/bin/env python3
"""Check all Maskface scalp distances independently with VTK's cell locator."""

import argparse
import hashlib
import json
from pathlib import Path

import mne
from mne.io.constants import FIFF
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import vtk
from vtk.util.numpy_support import numpy_to_vtk


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    fit = args.fit_root
    provenance = json.loads((fit / "provenance.json").read_text())
    inputs = provenance["input_sha256"]
    scalp, = [Path(p) for p in inputs if Path(p).name == "average_seven_maskface_outer_skin_surface"]
    native, = [Path(p) for p in inputs if Path(p).name == "sub-03_fwd.fif"]
    for path in (scalp, native):
        if sha(path) != inputs[str(path)]:
            raise ValueError(f"Saved input checksum differs: {path}")

    trans_path = fit / "sub-03-head-to-maskface-trans.fif"
    transform = mne.read_trans(trans_path)
    matrix = transform["trans"]
    rotation = matrix[:3, :3]
    if (transform["from"] != FIFF.FIFFV_COORD_HEAD or transform["to"] != FIFF.FIFFV_COORD_MRI
            or not np.isfinite(matrix).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7)
            or not np.allclose(matrix, provenance["transforms"]["nominal"]["refined"], rtol=0, atol=1e-7)):
        raise ValueError("Expected the nominal rigid HEAD-to-MRI FIF transform")

    channels = mne.read_forward_solution(native, verbose=False)["info"]["chs"]
    labels = [ch["ch_name"] for ch in channels]
    if (len(labels) != 256 or len(set(labels)) != 256
            or any(ch["coord_frame"] != FIFF.FIFFV_COORD_HEAD or ch["kind"] != FIFF.FIFFV_EEG_CH
                   for ch in channels)):
        raise ValueError("Expected 256 distinct EEG locations in HEAD coordinates")
    head = np.array([ch["loc"][:3] for ch in channels])
    if not np.isfinite(head).all():
        raise ValueError("Nonfinite sensor coordinate")
    electrodes = mne.transforms.apply_trans(transform, head) * 1000
    vertices, triangles = nib.freesurfer.read_geometry(scalp)

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float64), deep=True))
    cells = vtk.vtkCellArray()
    for triangle in triangles:
        cells.InsertNextCell(3, triangle.tolist())
    surface = vtk.vtkPolyData()
    surface.SetPoints(points)
    surface.SetPolys(cells)
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(surface)
    locator.BuildLocator()

    closest = np.empty_like(electrodes)
    distances = np.empty(len(labels))
    for index, electrode in enumerate(electrodes):
        point = [0.0, 0.0, 0.0]
        cell_id, sub_id, squared = vtk.reference(-1), vtk.reference(-1), vtk.reference(0.0)
        locator.FindClosestPoint(electrode.tolist(), point, cell_id, sub_id, squared)
        if int(cell_id) < 0:
            raise ValueError(f"No closest triangle for {labels[index]}")
        closest[index] = point
        distances[index] = np.sqrt(float(squared))
    if not np.allclose(distances, np.linalg.norm(electrodes - closest, axis=1), atol=1e-9):
        raise ValueError("VTK distances disagree with endpoint distances")

    previous = pd.read_csv(fit / "residuals_mm.csv").set_index("channel")
    if set(previous.index) != set(labels) or not previous.index.is_unique:
        raise ValueError("Original distance table has different electrodes")
    delta = distances - previous.loc[labels, "distance_mm"].to_numpy()
    max_delta = np.max(np.abs(delta))
    vertex_median, vertex_p95 = np.percentile(cKDTree(vertices).query(electrodes)[0], [50, 95])
    protocol = provenance["protocol"]
    status = ("PASS" if vertex_median <= protocol["median_limit_mm"]
              and vertex_p95 <= protocol["p95_limit_mm"] else "FAIL")
    median, p95 = np.percentile(distances, [50, 95])
    table = pd.DataFrame(dict(channel=labels, verified_distance_mm=distances,
                              original_distance_mm=previous.loc[labels, "distance_mm"].to_numpy(),
                              difference_mm=delta))
    for i, axis in enumerate("xyz"):
        table[f"electrode_{axis}_mm"] = electrodes[:, i]
        table[f"nearest_scalp_{axis}_mm"] = closest[:, i]
    e62, e248 = (distances[labels.index(name)] for name in ("e62", "e248"))
    out = args.output_root
    out.mkdir(parents=True, exist_ok=False)
    table.to_csv(out / "verified_distances.csv", index=False, float_format="%.9f")
    (out / "REPORT.md").write_text(
        "# Independent Maskface distance check · sub-03\n\n"
        "Read the original forward FIF sensors, saved rigid transform FIF and original scalp triangles. "
        f"VTK {vtk.vtkVersion.GetVTKVersion()} independently located the closest point on the full mesh. "
        "No ICP refit or original distance code was used. The comparison uses MRI surface RAS in mm.\n\n"
        f"e62 **{e62:.4f} mm** and e248 **{e248:.4f} mm**. The 256 distances have median "
        f"{median:.4f} mm, p95 {p95:.4f} mm, maximum {max(distances):.4f} mm and "
        f"{np.sum(distances > 20)} electrodes above 20 mm. The largest difference from the prior "
        f"results is {max_delta:.8g} mm.\n\n"
        f"The separate whole-head nearest-vertex criterion is **{status}** "
        f"(median {vertex_median:.4f} mm and p95 {vertex_p95:.4f} mm). "
        "These distances verify the calculation under the saved exploratory transform. "
        "The fit remains exploratory.\n\n"
        f"Input SHA-256 checksums\n\n"
        f"- Scalp {sha(scalp)}\n- Forward {sha(native)}\n- Saved transform {sha(trans_path)}\n"
    )
    print(f"e62={e62:.6f} mm; e248={e248:.6f} mm; median={median:.6f}; p95={p95:.6f}")
    print(f"Maximum absolute difference: {max_delta:.8g} mm. Nearest-vertex gate: {status}.")
    if max_delta > 0.0001:
        raise ValueError("Independent distances differ by more than 0.0001 mm")


if __name__ == "__main__":
    main()
