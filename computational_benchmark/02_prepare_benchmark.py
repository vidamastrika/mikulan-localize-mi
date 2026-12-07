"""Write the stage boundary audit and the inventory of scenario setup overhead."""
import re
from datetime import UTC, datetime
from pathlib import Path

from common import MANIFEST, METHODS, SCENARIOS, parser, read_json, write_csv
from inventory import AVG, require

BOUNDARIES = {
    "MNE": "Construct inverse operator, apply MNE and identify hemisphere peak",
    "dSPM": "Construct inverse operator, apply dSPM normalization and identify hemisphere peak",
    "sLORETA": "Construct inverse operator, apply sLORETA normalization and identify hemisphere peak",
    "eLORETA": "Construct inverse operator, run eLORETA weighting/application and identify hemisphere peak",
    "Continuous-ECD": "Fit dipoles with the prepared BEM/transform and choose maximum GOF",
    "RAP-MUSIC": "Initialize and fit one dipole and choose maximum GOF",
    "LCMV": "Estimate method-specific data covariance, build and apply filter, identify hemisphere peak",
    "MxNE": "Initialize and solve mixed-norm estimate and identify hemisphere peak",
    "irMxNE": "Initialize and run iterative mixed-norm estimate and identify hemisphere peak",
    "Gamma-MAP": "Initialize and run gamma optimization and identify hemisphere peak",
    "Champagne": "Construct solver, build/apply inverse and identify hemisphere peak",
    "SESAME": "Seed, initialize particles, sample posterior, generate STC and identify hemisphere peak",
}
EVALUATION = {
    "within": "Load reference and transform, map selected source to participant surface/MRI and compute Euclidean distance",
    "no-warp": "Load reference and transform, derive held-out HEAD midpoint, compare to model HEAD peak",
    "fsaverage": "Retrieve audited individual HEAD midpoint and compare to fsaverage HEAD peak",
    "average-seven": "Retrieve audited individual HEAD midpoint and compare to Maskface HEAD peak",
}


def maskface_history(manifest):
    base = AVG / "maskface_template/outputs"
    artifacts = manifest.get("setup_artifacts") or {
        "template_manifest": base / "03_template/run_05/manifest.json",
        "template_log": base / "03_template/run_05/construction.log",
        "anatomy_manifest": base / "05_freesurfer/run_07/manifest.json",
        "reconstruction_log": base / "05_freesurfer/run_07/recon-all.log",
    }
    paths = {key: Path(value) for key, value in artifacts.items()}
    template = read_json(paths["template_manifest"])
    anatomy = read_json(paths["anatomy_manifest"])
    require(template["status"] == anatomy["status"] == "COMPLETE", "Incomplete Maskface setup archive")
    require(anatomy["input_template"].endswith("/03_template/run_05/group_template0.nii.gz"),
            "Maskface setup archive and forward's FreeSurfer input differ")
    template_times = re.findall(r"Script executed in (\d+) seconds", paths["template_log"].read_text())
    require(len(template_times) == 1, "Ambiguous ANTs template runtime")
    lines = paths["reconstruction_log"].read_text()
    stamps = re.findall(
        r"^Started at (.+? UTC \d{4}) *\nEnded +at (.+? UTC \d{4}) *\n"
        r"#@#%# recon-all-run-time-hours [0-9.]+\n"
        r"recon-all -s average_seven_maskface finished without error", lines, re.MULTILINE)
    require(len(stamps) == 1, "Ambiguous FreeSurfer runtime")
    start, end = [datetime.strptime(stamp, "%a %b %d %H:%M:%S UTC %Y").replace(tzinfo=UTC)
                  for stamp in stamps[0]]
    return {
        "template construction": (int(template_times[0]), str(paths["template_log"]) + " | ANTs construction wrapper elapsed"),
        "anatomical model construction": ((end - start).total_seconds(),
            str(paths["reconstruction_log"]) + " | recon-all only; separate watershed, BEM and source-space timings unavailable"),
    }


def main():
    args = parser(__doc__).parse_args()
    out = args.output
    manifest = read_json(out / MANIFEST)
    excluded = "Imports, logging sinks, audit/hashing, archive comparison, serialization, diagnostics, plotting"
    measured_maskface_history = maskface_history(manifest)
    timing = []
    overhead = []
    for scenario in SCENARIOS:
        for method in METHODS:
            setup = "Load released EEG and existing forward, match channels, average-reference, select channels, estimate auto noise covariance, create target evoked"
            if method == "Continuous-ECD":
                setup += ", load existing BEM and required fit-transform metadata"
            timing.append(dict(scenario=scenario, method=method, stage_a=setup, stage_b=BOUNDARIES[method],
                               stage_c=EVALUATION[scenario], excluded=excluded))
        template = manifest["templates"].get(scenario)
        phases = {
            "anatomical model construction": ("REUSED_RESOURCE", "Existing BEM and source spaces, with source spaces embedded in the forwards"),
            "template construction": ("REUSED_RESOURCE" if template else "NOT_APPLICABLE",
                                      "Existing template anatomy" if template else "Individual anatomy"),
            "electrode alignment": ("REUSED_RESOURCE", "Frozen model electrode geometry and montage policy"),
            "forward model construction": ("REUSED_RESOURCE", template["forward"] if template else "Released dataset individual forwards"),
            "parameter-grid exploration": ("REUSED_RESOURCE", "Archived parameter-grid results"),
            "parameter selection": ("REUSED_RESOURCE", "Final all-pass configuration" if scenario == "within" else "Frozen held-out-subject LOSO selection"),
        }
        for phase, (resource, details) in phases.items():
            status = "NOT_APPLICABLE" if resource == "NOT_APPLICABLE" else "UNAVAILABLE"
            seconds = ""
            if scenario == "average-seven" and phase in measured_maskface_history:
                status = "VERIFIED_HISTORICAL"
                seconds, details = measured_maskface_history[phase]
            if phase == "forward model construction" and template:
                md = template["forward_manifest"]
                if md["status"] == "PASS_EXPLORATORY_FORWARD_NUMERICAL_ONLY" and md["runtime_seconds"] > 0:
                    status, seconds = "VERIFIED_HISTORICAL", md["runtime_seconds"]
                    details += " | 01_forward_manifest.json build phase includes forward creation, serialization, reload, validation and hashing"
            overhead.append(dict(scenario=scenario, setup_stage=phase, resource_status=resource,
                                 timing_status=status, seconds=seconds, provenance=details))
    write_csv(out / "03_timing_boundary_audit.csv", timing[0], timing)
    write_csv(out / "13_scenario_setup_overhead.csv", overhead[0], overhead)


if __name__ == "__main__":
    main()
