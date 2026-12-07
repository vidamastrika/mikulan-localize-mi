"""Isolate the original inverse policies from their grid and archive bookkeeping."""
import ast
import contextlib
import importlib.util
import inspect
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd

from common import METHODS, ROOT, read_csv, read_json
from inventory import COVARIANCE, FROZEN, NOW, TARGET, bem_path, forward_path, require, truth_paths

sys.path.insert(0, str(ROOT / "src"))
from localize_mi import load_run, inverse, metrics


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def definitions(path, names, class_name=None):
    tree = ast.parse(path.read_text(), filename=str(path))
    scope = tree.body
    if class_name:
        scope = next(node.body for node in scope if isinstance(node, ast.ClassDef) and node.name == class_name)
    nodes = [node for node in scope if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in nodes} == set(names), f"Frozen policy definitions missing in {path}")
    return nodes


def compile_defs(path, nodes, namespace):
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec"),
         namespace)


def frozen_dispatch(path):
    """Pass prepared inputs into the frozen dispatch and return its native peak.

    The three structural assertions fail closed if the upstream dispatch changes.
    BEM is already loaded, and any coordinate conversion occurs in evaluation.
    """
    nodes = definitions(path, {"boolean"})
    solve, = definitions(path, {"solve"}, "Engine")
    prep = solve.body[3]
    require(ast.unparse(prep) == "fwd, epochs, cov, evoked, meta = self.prepare(job, c)",
            "Frozen preparation call changed")
    solve.args.args.append(ast.arg(arg="prepared"))
    prep.value = ast.Name(id="prepared", ctx=ast.Load())
    bem_branch = [node for node in ast.walk(solve) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "m == 'Continuous-ECD'"]
    require(len(bem_branch) == 1, "Frozen ECD branch changed")
    branch = bem_branch[0]
    require([ast.unparse(x) for x in branch.body[:3]] == [
        "bem = find_bem(self.args.bem_root, job['model_subject'])",
        "meta['bem_path'] = str(bem)", "meta['bem_sha256'] = digest(bem)"],
        "Frozen BEM setup changed")
    branch.body[:3] = ast.parse("bem = self.bem").body
    fit = branch.body[1].value
    require(ast.unparse(fit.args[2]) == "str(bem)", "Frozen BEM argument changed")
    fit.args[2] = ast.Name(id="bem", ctx=ast.Load())
    last = solve.body[-1]
    require(isinstance(last, ast.Return) and "estimated_head_x_mm" in ast.unparse(last),
            "Frozen return policy changed")
    solve.body[-1:] = ast.parse("return head, int(vertex), float(tm)").body

    def peak_native(stc, forward, hemisphere, _mne):
        if not stc.data.size or not np.isfinite(stc.data).all() or not np.any(np.abs(stc.data) > 0):
            raise ValueError("Empty/nonfinite/all-zero source estimate")
        vertex, stamp = stc.get_peak(hemi=hemisphere, mode="abs")
        return np.asarray(forward["src"][0 if hemisphere == "lh" else 1]["rr"][vertex], float), vertex, stamp

    ns = dict(METHODS=METHODS, np=np, inspect=inspect, peak_head=peak_native)
    compile_defs(path, [*nodes, solve, *definitions(path, {"champagne", "sesame"}, "Engine")], ns)
    return type("FrozenDispatch", (), {name: ns[name] for name in ("solve", "sesame", "champagne")})


class Adapters:
    def __init__(self, manifest):
        self.dataset = Path(manifest["dataset"])
        self.within_grid = load_module(ROOT / "scripts/09_full_parameter_grid.py", "benchmark_grid09")
        self.additional = load_module(ROOT / "scripts/15_full_additional_method_grid.py", "benchmark_grid15")
        self.next_grid = load_module(ROOT / "scripts/23_full_next_method_grid.py", "benchmark_grid23")
        self.next_grid.pilot.require_sesame()
        self.next_grid.pilot.require_champagne_solver()
        self.next_grid.ensure_projector_compatibility()
        frozen_inverse = load_module(FROZEN / "src/localize_mi/inverse.py", "benchmark_no_warp_inverse")
        frozen_grid = load_module(FROZEN / "scripts/09_full_parameter_grid.py", "benchmark_no_warp_grid")
        self.cross = {"no-warp": SimpleNamespace(
            dispatch=frozen_dispatch(NOW / "scripts/03_run_localization.py"),
            inverse=frozen_inverse, grid=frozen_grid)}
        self.templates = {}
        for scenario, template in manifest["templates"].items():
            snapshots = Path(template["snapshots"])
            dispatch = frozen_dispatch(snapshots / "engine_03_run_localization.py")
            template_inverse = load_module(snapshots / "inverse_inverse.py", f"benchmark_{scenario}_inverse")
            dispatch_grid = dict(np=np)
            grid_path = snapshots / "grid_09_full_parameter_grid.py"
            compile_defs(grid_path, definitions(grid_path, {"positions_from_forward", "fixed_spatial_subsets",
                                                           "replace_bad_nominal"}), dispatch_grid)
            grid = SimpleNamespace(**{name: dispatch_grid[name] for name in
                                      ("fixed_spatial_subsets", "replace_bad_nominal")})
            geometry = read_csv(Path(template["coordinates"]))
            names = [r["dataset_channel"] for r in geometry]
            positions = np.array([[float(r[f"template_head_{axis}_m"]) for axis in "xyz"] for r in geometry])
            fake = {"info": {"ch_names": names, "chs": [{"loc": p} for p in positions]}}
            subsets = read_json(Path(template["subsets"]))["subsets"]
            require(grid.fixed_spatial_subsets(fake)[2] == subsets, "Frozen template subsets differ")
            io_path = snapshots / "io_io.py"
            event_env = dict(np=np)
            compile_defs(io_path, definitions(io_path, {"_create_mne_events"}), event_env)
            event_env.pop("__builtins__")
            recon = snapshots / "03_reconstruct.py.txt"
            factory, = definitions(recon, {"make_engine"})
            cls = next(node for node in factory.body if isinstance(node, ast.ClassDef))
            loader, = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "load_eeg"]
            ns = dict(args=SimpleNamespace(dataset=self.dataset), np=np, pd=pd, mne=mne, json=json,
                      re=re, require=require, names=names, positions_dict=dict(zip(names, positions)),
                      event_env=event_env)
            compile_defs(recon, [loader], ns)
            capacity = load_module(snapshots / "capacity_sesame_capacity_compat.py", f"benchmark_{scenario}_capacity")
            from sesameeg.utils import smc_utils
            replacement, _ = capacity.adapt(smc_utils._compute_euclidean_neigh_matrix)
            self.templates[scenario] = SimpleNamespace(
                forward=template["forward"], bem=template["bem"], loader=ns["load_eeg"], names=names, positions=positions, subsets=subsets,
                sesame_neighbors=replacement)
            self.cross[scenario] = SimpleNamespace(dispatch=dispatch, inverse=template_inverse, grid=grid)

    @contextlib.contextmanager
    def solver_environment(self, job):
        template = self.templates.get(job["scenario"])
        if template is None or job["method"] != "SESAME":
            yield
            return
        from sesameeg.utils import smc_utils
        original = smc_utils._compute_euclidean_neigh_matrix
        smc_utils._compute_euclidean_neigh_matrix = template.sesame_neighbors
        try:
            yield
        finally:
            smc_utils._compute_euclidean_neigh_matrix = original

    def prepare(self, job):
        scenario, subject, run = (job[k] for k in ("scenario", "subject", "run"))
        model, method = job["model_subject"], job["method"]
        if scenario in self.templates:
            template = self.templates[scenario]
            fwd = mne.read_forward_solution(template.forward, verbose=False)
            epochs, pair, side = template.loader(SimpleNamespace(last_run=None), dict(test_subject=subject, run=run))
            description = ""  # Template evaluation retrieves the frozen HEAD reference.
            names, positions, subsets = template.names, template.positions, template.subsets
            policy = self.cross[scenario]
            bem = mne.read_bem_solution(template.bem, verbose=False) if method == "Continuous-ECD" else None
        else:
            loaded = load_run(self.dataset, subject, run=run)
            epochs = loaded.epochs
            description = loaded.metadata["Description"]
            pair, _, side = metrics.parse_stimulation_description(description)
            if scenario == "within":
                fwd = loaded.forward
                policy = SimpleNamespace(grid=self.within_grid, inverse=inverse)
            else:
                fwd = mne.read_forward_solution(forward_path(self.dataset, model), verbose=False)
                positions_by_name = {c["ch_name"]: np.asarray(c["loc"][:3], float)
                                     for c in fwd["info"]["chs"]}
                epochs.set_montage(mne.channels.make_dig_montage(ch_pos=positions_by_name, coord_frame="head"),
                                   on_missing="raise", verbose=False)
                policy = self.cross[scenario]
            bem = mne.read_bem_solution(bem_path(model), verbose=False) if method == "Continuous-ECD" else None
            names, positions, subsets = None, None, None
        montage = job["montage"]
        if montage != "all_good" and subsets is None:
            nominal_model = job["montage_template_subject"]
            nominal_forward = (fwd if nominal_model == model else loaded.forward if nominal_model == subject
                               else mne.read_forward_solution(forward_path(self.dataset, nominal_model), verbose=False))
            names, positions, subsets = policy.grid.fixed_spatial_subsets(nominal_forward)
        good = [name for name in epochs.ch_names if name not in epochs.info["bads"]]
        linear_within = scenario == "within" and method in METHODS[:4]
        if scenario == "within" and not linear_within:
            epochs = epochs.copy().pick("eeg", exclude="bads")
        referenced = policy.inverse.apply_average_reference(epochs)
        if montage == "all_good":
            actual = good
            chosen = referenced if scenario == "within" else referenced.copy().pick(actual)
        else:
            actual, _ = policy.grid.replace_bad_nominal(subsets[montage], names, positions, good)
            chosen = referenced.copy().pick(actual)
        cov = policy.inverse.estimate_noise_covariance(chosen, *COVARIANCE, method="auto", verbose=False)
        evoked = policy.inverse.create_target_evoked(chosen, *TARGET)
        fit_transform = (self.additional.pilot.load_head_to_mri_transform(self.dataset, subject)
                         if scenario == "within" and method == "Continuous-ECD" else None)
        return SimpleNamespace(fwd=fwd, epochs=chosen, cov=cov, evoked=evoked, description=description,
                               side=side, pair=pair, actual=actual, bem=bem, fit_transform=fit_transform)

    def reconstruct(self, job, prepared):
        method, cfg = job["method"], job["parameters"]
        fwd, ep, cov, evoked = prepared.fwd, prepared.epochs, prepared.cov, prepared.evoked
        if job["scenario"] != "within":
            policy = self.cross[job["scenario"]]
            engine = policy.dispatch()
            engine.mne, engine.inverse, engine.bem = mne, policy.inverse, prepared.bem
            engine.args = SimpleNamespace(quiet=True)
            engine.pilot19 = lambda: self.next_grid.pilot
            return engine.solve(job, cfg, (fwd, ep, cov, evoked, {"hemisphere": prepared.side}))
        if method in METHODS[:4]:
            operator = inverse.create_inverse_operator(ep, fwd, cov, loose=float(cfg["loose"]),
                                                       depth=float(cfg["depth"]), verbose=False)
            stc, _, _ = inverse.apply_inverse_method(evoked, operator, method, float(cfg["snr"]), verbose=False)
        elif method in ("Continuous-ECD", "RAP-MUSIC"):
            if method == "Continuous-ECD":
                dip, _ = mne.fit_dipole(evoked, cov, prepared.bem, prepared.fit_transform,
                                        min_dist=float(cfg["ecd_min_dist_mm"]), n_jobs=None, verbose=False)
            else:
                dipoles, _ = self.additional.pilot.run_rap_music(evoked, fwd, cov, 1, True)
                dip, = dipoles
            index = int(np.argmax(dip.gof))
            return np.asarray(dip.pos[index], float), -1, float(dip.times[index])
        elif method == "LCMV":
            half = float(cfg["lcmv_window_half_ms"]) / 1000
            data_cov = self.additional.compute_lcmv_data_covariance(ep, cfg["lcmv_data_covariance_method"],
                                                                    -half, half, True)
            weight = cfg["lcmv_weight_norm"]
            stc = self.additional.run_lcmv(evoked, fwd, cov, data_cov, float(cfg["lcmv_reg"]),
                                           None if weight.lower() in ("none", "null") else weight, True)
        elif method == "MxNE":
            stc, _ = self.additional.pilot.run_mxne(evoked, fwd, cov, float(cfg["mxne_alpha"]),
                                                   float(cfg["mxne_loose"]), float(cfg["mxne_depth"]), True)
        elif method == "irMxNE":
            stc, _ = self.next_grid.pilot.run_irmxne(evoked, fwd, cov, float(cfg["irmxne_alpha"]),
                                                   float(cfg["irmxne_loose"]), float(cfg["irmxne_depth"]),
                                                   int(cfg["irmxne_iterations"]), True)
        elif method == "Gamma-MAP":
            stc, _ = self.next_grid.run_gamma(evoked, fwd, cov, {**cfg,
                "gamma_xyz_same_gamma": str(cfg["gamma_xyz_same_gamma"]).lower() == "true"}, True)
        elif method == "SESAME":
            _, stc, _, _ = self.next_grid.run_sesame(evoked, fwd, float(cfg["sesame_fs"]), True)
        elif method == "Champagne":
            stc, _, _ = self.next_grid.run_champagne(evoked, fwd, cov, float(cfg["champagne_pruning_thresh"]), True)
        else:
            raise ValueError(f"Unsupported method {method}")
        vertex, stamp = stc.get_peak(hemi=prepared.side, mode="abs")
        source = fwd["src"][0 if prepared.side == "lh" else 1]
        return np.asarray(source["rr"][vertex], float), int(vertex), float(stamp)

    def evaluate(self, job, prepared, peak):
        position, vertex, _ = peak
        contacts, transform_file = truth_paths(self.dataset, job["subject"])
        if job["scenario"] in self.templates:
            # The template evaluation used the separately audited individual-HEAD midpoint.
            ref = self.template_reference(job)
            return self.cross_distance(prepared, position, vertex, ref)
        stimulation = metrics.load_stimulation_info(prepared.description, contacts)
        transform = metrics.load_surface_transform(transform_file)
        if job["scenario"] == "within":
            endpoint = (metrics.source_vertex_coordinate(prepared.fwd, transform, prepared.side, vertex)
                        if vertex != -1 else np.asarray(mne.transforms.apply_trans(transform, position), float))
            return float(np.linalg.norm(endpoint - stimulation.midpoint) * 1000)
        ref = (np.linalg.inv(np.asarray(transform, float)) @ np.r_[stimulation.midpoint, 1])[:3] * 1000
        return self.cross_distance(prepared, position, vertex, ref)

    def template_reference(self, job):
        from inventory import FSOUT
        reference = FSOUT / "04_evaluate_diagnostics/02_ground_truth_diagnostic_reference.csv"
        with reference.open() as stream:
            import csv
            row = next(r for r in csv.DictReader(stream)
                       if (r["test_subject"], r["run"]) == (job["subject"], job["run"]))
        return np.asarray([float(row[f"gt_head_{axis}_mm"]) for axis in "xyz"])

    @staticmethod
    def cross_distance(prepared, position, vertex, reference_mm):
        if vertex != -1:
            from mne.io.constants import FIFF
            frame = prepared.fwd["src"][0 if prepared.side == "lh" else 1]["coord_frame"]
            if frame == FIFF.FIFFV_COORD_MRI:
                transform = prepared.fwd["mri_head_t"]
                if transform["from"] == FIFF.FIFFV_COORD_HEAD:
                    transform = mne.transforms.invert_transform(transform)
                position = mne.transforms.apply_trans(transform, position)
            elif frame != FIFF.FIFFV_COORD_HEAD:
                raise ValueError(f"Unknown source-coordinate frame {frame}")
        return float(np.linalg.norm(position * 1000 - reference_mm))
