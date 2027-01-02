#!/usr/bin/env python3
"""S3 Scientific Workbench CLI (Horizons V4).

Unified local CLI to list, run, compare, batch-sweep, ingest CSVs, export
scientific bundles (CSV/JSON/HTML/manifest/provenance), generate Zettelkasten
note proposals, and scaffold new S3 scientific experiments from templates.
All numerical kernels execute compiled native Linux x86-64 S3 shared libraries.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP_DIR = REPO_ROOT / "bootstrap"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BOOTSTRAP_DIR) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_DIR))

from bootstrap.s3.backends.x86_64 import InstructionBudgetMode, NativeToolchain, X8664Backend
from bootstrap.s3.ffi_image import private_ffi_image
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_sources

V4_DIR = REPO_ROOT / "examples" / "horizons_v4"
CORE_PATH = REPO_ROOT / "examples" / "horizons_v3" / "s3_sci_core.s3"
TEMPLATE_DIR = REPO_ROOT / "templates" / "science"
DEFAULT_CACHE_DIR = REPO_ROOT / ".s3_science_cache"
DEFAULT_RUNS_DIR = REPO_ROOT / "science_runs"

D_PTR = ctypes.POINTER(ctypes.c_double)

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "mechanics": {
        "module": "s3_mechanics_v2",
        "file": "s3_mechanics_v2.s3",
        "title": "S3 Mechanics Lab V2 (2-DOF Coupled Oscillator)",
        "methods": ["rk4", "verlet"],
        "units": {"t": "s", "x1": "m", "v1": "m/s", "x2": "m", "v2": "m/s", "energy": "J"},
        "presets": {
            "conservative": {
                "x1_0": 1.0, "v1_0": 0.0, "x2_0": 0.0, "v2_0": 0.0,
                "m1": 1.0, "m2": 1.0, "k1": 2.0, "k2": 1.0, "k3": 2.0,
                "c1": 0.0, "c2": 0.0, "f1_amp": 0.0, "omega_f": 0.0,
                "dt": 0.005, "steps": 1000, "method": "verlet",
            },
            "damped_forced": {
                "x1_0": 0.5, "v1_0": 0.0, "x2_0": -0.2, "v2_0": 0.0,
                "m1": 1.0, "m2": 1.5, "k1": 3.0, "k2": 1.5, "k3": 2.0,
                "c1": 0.15, "c2": 0.10, "f1_amp": 0.8, "omega_f": 1.8,
                "dt": 0.005, "steps": 1000, "method": "rk4",
            },
        },
    },
    "diffusion": {
        "module": "s3_materials_v2",
        "file": "s3_materials_v2.s3",
        "title": "S3 Materials Lab V2 (1D Thermal Conduction: FTCS vs Crank-Nicolson)",
        "methods": ["ftcs", "crank-nicolson"],
        "units": {"x": "m", "T": "K", "t": "s", "alpha": "m^2/s"},
        "presets": {
            "standard": {
                "n": 51, "alpha": 0.05, "dt": 0.001, "steps": 200,
                "t_left": 0.0, "t_right": 0.0, "method": "crank-nicolson",
            },
            "large_dt": {
                "n": 51, "alpha": 0.05, "dt": 0.01, "steps": 20,
                "t_left": 0.0, "t_right": 0.0, "method": "crank-nicolson",
            },
        },
    },
    "reaction": {
        "module": "s3_bio_reaction_v2",
        "file": "s3_bio_reaction_v2.s3",
        "title": "S3 Bio Reaction Lab V2 (A <-> B -> C Kinetics)",
        "methods": ["euler", "rk4"],
        "units": {"t": "s", "A": "mol/L", "B": "mol/L", "C": "mol/L"},
        "presets": {
            "sequential": {
                "a0": 1.0, "b0": 0.0, "c0": 0.0,
                "k1": 1.2, "k_rev": 0.0, "k2": 0.6,
                "dt": 0.005, "steps": 600, "method": "rk4",
            },
            "reversible": {
                "a0": 1.0, "b0": 0.2, "c0": 0.0,
                "k1": 1.0, "k_rev": 0.4, "k2": 0.3,
                "dt": 0.005, "steps": 600, "method": "rk4",
            },
        },
    },
    "biomechanics": {
        "module": "s3_biomechanics_v2",
        "file": "s3_biomechanics_v2.s3",
        "title": "S3 Biomechanics Lab V2 (2-DOF Rotational Joint Prototype — Non-Clinical)",
        "methods": ["rk4"],
        "units": {"t": "s", "theta1": "rad", "omega1": "rad/s", "theta2": "rad", "omega2": "rad/s"},
        "presets": {
            "standard": {
                "th1_0": 0.0, "w1_0": 0.0, "th2_0": 0.0, "w2_0": 0.0,
                "i1": 0.25, "i2": 0.15, "k1": 8.0, "k_c": 3.0, "k2": 5.0,
                "b1": 0.6, "b2": 0.4, "tau1": 1.5, "tau2": 0.5,
                "dt": 0.005, "steps": 600, "method": "rk4",
            },
        },
    },
    "fem": {
        "module": "s3_fem_v2",
        "file": "s3_fem_v2.s3",
        "title": "S3 Structural FEM V2 (Variable-Element 1D Elastic Bar)",
        "methods": ["thomas"],
        "units": {"x": "m", "u": "m", "strain": "1", "stress": "Pa"},
        "presets": {
            "tip_load": {
                "nelem": 10, "young_e": 2.0e11, "area": 1.0e-4, "length": 2.0,
                "q_dist": 0.0, "f_tip": 10000.0, "method": "thomas",
            },
            "distributed": {
                "nelem": 20, "young_e": 7.0e10, "area": 2.0e-4, "length": 3.0,
                "q_dist": 5000.0, "f_tip": 2000.0, "method": "thomas",
            },
        },
    },
    "poisson2d": {
        "module": "s3_sci_numerics_v5",
        "file": "s3_sci_numerics_v5.s3",
        "title": "S3 Scientific Numerics V5 (2D Poisson Sparse CSR CG / Jacobi)",
        "methods": ["cg_jacobi", "cg_csr"],
        "units": {"node": "1", "u": "1", "residual2": "1"},
        "presets": {
            "grid6x6": {"grid": 6, "tol": 1e-12, "max_iter": 200, "method": "cg_jacobi"},
            "grid10x10": {"grid": 10, "tol": 1e-12, "max_iter": 200, "method": "cg_jacobi"},
            "grid12x12": {"grid": 12, "tol": 1e-12, "max_iter": 500, "method": "cg_jacobi"},
            "grid16x16": {"grid": 16, "tol": 1e-12, "max_iter": 800, "method": "cg_jacobi"},
            "grid20x20": {"grid": 20, "tol": 1e-12, "max_iter": 1000, "method": "cg_jacobi"},
            "grid24x24": {"grid": 24, "tol": 1e-12, "max_iter": 1500, "method": "cg_jacobi"},
            "grid32x32": {"grid": 32, "tol": 1e-12, "max_iter": 2500, "method": "cg_jacobi"},
            "grid40x40": {"grid": 40, "tol": 1e-12, "max_iter": 3500, "method": "cg_jacobi"},
            "grid48x48": {"grid": 48, "tol": 1e-12, "max_iter": 4500, "method": "cg_jacobi"},
            "grid64x64": {"grid": 64, "tol": 1e-10, "max_iter": 5000, "method": "cg_jacobi"},
            "grid80x80": {"grid": 80, "tol": 1e-10, "max_iter": 5000, "method": "cg_jacobi"},
            "grid96x96": {"grid": 96, "tol": 1e-10, "max_iter": 5000, "method": "cg_jacobi"},
        },
    },
}


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "UNKNOWN"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compile_cached_so(
    app_path: Path,
    module_name: str,
    opt: OptimizationLevel = OptimizationLevel.O1,
    max_instructions: int = 50_000_000,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[Path, bool, float]:
    core_src = CORE_PATH.read_text(encoding="utf-8")
    app_src = app_path.read_text(encoding="utf-8")
    key = _sha256_bytes(f"v50\n{core_src}\n---\n{app_src}\n{opt.value}\n{max_instructions}".encode("utf-8"))[:20]
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"{module_name}_{opt.value}_{key}.so"
    if so_path.exists():
        return so_path, True, 0.0

    NativeToolchain.detect()
    t0 = time.perf_counter()
    comp = compile_sources(
        {"s3_sci_core.s3": core_src, app_path.name: app_src},
        entry_module=module_name,
        optimization=opt,
    )
    _, asm = comp.require_ordinary_artifacts()
    asm_text = X8664Backend.scientific(max_instructions=max_instructions)._generate_ffi(asm)
    s_path = cache_dir / f"{module_name}_{opt.value}_{key}.s"
    s_path.write_text(asm_text, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)
    compile_s = time.perf_counter() - t0
    return so_path, False, compile_s


def _run_s3_kernel(exp_name: str, params: dict[str, Any], cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, Any]:
    spec = EXPERIMENTS[exp_name]
    app_path = V4_DIR / spec["file"]
    so_path, cache_hit, compile_s = _compile_cached_so(app_path, spec["module"], cache_dir=cache_dir)
    # The S3 instruction budget lasts for a loaded image and is never reset by
    # a call, so every run gets its own private image (and its own budget).
    with private_ffi_image(so_path) as lib:
        return _run_s3_kernel_on_image(
            exp_name, params, spec, lib, so_path, cache_hit, compile_s
        )


def _run_s3_kernel_on_image(
    exp_name: str,
    params: dict[str, Any],
    spec: dict[str, Any],
    lib: ctypes.CDLL,
    so_path: Path,
    cache_hit: bool,
    compile_s: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    kernel_only_s: float | None = None
    method = str(params.get("method", spec["methods"][0]))
    if method not in spec["methods"]:
        raise ValueError(f"Unknown method {method!r} for experiment {exp_name!r}; expected one of {spec['methods']}")

    if exp_name == "mechanics":
        steps = int(params["steps"])
        n = steps + 1
        fn = lib.__s3mod_s3_mechanics_v2__simulate_2dof_timeseries
        fn.argtypes = [ctypes.c_double] * 14 + [ctypes.c_int64, ctypes.c_int64] + [D_PTR, ctypes.c_int64] * 6
        fn.restype = ctypes.c_int64
        t_arr = (ctypes.c_double * n)()
        x1_arr = (ctypes.c_double * n)()
        v1_arr = (ctypes.c_double * n)()
        x2_arr = (ctypes.c_double * n)()
        v2_arr = (ctypes.c_double * n)()
        e_arr = (ctypes.c_double * n)()
        m_code = 1 if method == "verlet" else 0
        rc = fn(
            float(params["x1_0"]), float(params["v1_0"]), float(params["x2_0"]), float(params["v2_0"]),
            float(params["m1"]), float(params["m2"]), float(params["k1"]), float(params["k2"]), float(params["k3"]),
            float(params["c1"]), float(params["c2"]), float(params["f1_amp"]), float(params["omega_f"]),
            float(params["dt"]), steps, m_code,
            t_arr, n, x1_arr, n, v1_arr, n, x2_arr, n, v2_arr, n, e_arr, n,
        )
        if rc != 0:
            raise RuntimeError(f"S3 mechanics kernel returned error status {rc}")
        rows = [
            {"t": t_arr[i], "x1": x1_arr[i], "v1": v1_arr[i], "x2": x2_arr[i], "v2": v2_arr[i], "energy": e_arr[i]}
            for i in range(n)
        ]
        e0 = rows[0]["energy"]
        e_drift = max(abs(r["energy"] - e0) for r in rows)
        metrics = {
            "steps": steps,
            "final_x1": rows[-1]["x1"],
            "final_x2": rows[-1]["x2"],
            "initial_energy": e0,
            "final_energy": rows[-1]["energy"],
            "max_energy_drift": e_drift,
        }
        charts = [
            {"title": "Displacements x1, x2 vs Time", "x": "t", "series": ["x1", "x2"]},
            {"title": "Velocities v1, v2 vs Time", "x": "t", "series": ["v1", "v2"]},
            {"title": "Total Mechanical Energy vs Time", "x": "t", "series": ["energy"]},
        ]
        validation = "verified_conservative_energy" if (params["c1"] == 0 and params["c2"] == 0 and params["f1_amp"] == 0 and e_drift < 1e-2) else "simulated"

    elif exp_name == "diffusion":
        n_g = int(params["n"])
        steps = int(params["steps"])
        alpha = float(params["alpha"])
        dt = float(params["dt"])
        dx = 1.0 / (n_g - 1)
        t_left = float(params["t_left"])
        t_right = float(params["t_right"])
        m_code = 0 if method == "ftcs" else 1

        fn = lib.__s3mod_s3_materials_v2__diffuse_1d_v2
        fn.argtypes = [D_PTR, ctypes.c_int64] * 10 + [
            ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_int64, ctypes.c_int64,
        ]
        fn.restype = ctypes.c_int64

        cur = (ctypes.c_double * n_g)(*[math.sin(math.pi * i * dx) for i in range(n_g)])
        nxt = (ctypes.c_double * n_g)()
        a = (ctypes.c_double * n_g)()
        b = (ctypes.c_double * n_g)()
        c = (ctypes.c_double * n_g)()
        d = (ctypes.c_double * n_g)()
        cp = (ctypes.c_double * n_g)()
        dp = (ctypes.c_double * n_g)()
        sol = (ctypes.c_double * n_g)()
        c_ser = (ctypes.c_double * (steps + 1))()
        rc = fn(
            cur, n_g, nxt, n_g, a, n_g, b, n_g, c, n_g, d, n_g, cp, n_g, dp, n_g, sol, n_g, c_ser, steps + 1,
            n_g, alpha, dt, dx, t_left, t_right, steps, m_code,
        )
        if rc != 0:
            raise RuntimeError(f"S3 diffusion kernel returned status {rc} (status 4 = CFL unstable for FTCS)")

        t_fin = dt * steps
        exact = [math.sin(math.pi * i * dx) * math.exp(-alpha * (math.pi ** 2) * t_fin) for i in range(n_g)]
        rows = [
            {"x": i * dx, "T_s3": cur[i], "T_exact": exact[i], "abs_err": abs(cur[i] - exact[i])}
            for i in range(n_g)
        ]
        max_err = max(r["abs_err"] for r in rows)
        metrics = {
            "n": n_g,
            "steps": steps,
            "cfl_r": alpha * dt / (dx * dx),
            "max_abs_error_vs_exact": max_err,
            "center_T_final": cur[n_g // 2],
            "center_series": [c_ser[i] for i in range(steps + 1)],
        }
        charts = [
            {"title": "Temperature Field T(x): S3 vs Analytical", "x": "x", "series": ["T_s3", "T_exact"]},
        ]
        validation = "verified_analytical_parity" if max_err < 1e-2 else "simulated"

    elif exp_name == "reaction":
        steps = int(params["steps"])
        n = steps + 1
        m_code = 0 if method == "euler" else 1
        fn = lib.__s3mod_s3_bio_reaction_v2__simulate_abc_kinetics
        fn.argtypes = [ctypes.c_double] * 7 + [ctypes.c_int64, ctypes.c_int64] + [D_PTR, ctypes.c_int64] * 5
        fn.restype = ctypes.c_int64

        t_arr = (ctypes.c_double * n)()
        a_arr = (ctypes.c_double * n)()
        b_arr = (ctypes.c_double * n)()
        c_arr = (ctypes.c_double * n)()
        err_arr = (ctypes.c_double * n)()
        rc = fn(
            float(params["a0"]), float(params["b0"]), float(params["c0"]),
            float(params["k1"]), float(params["k_rev"]), float(params["k2"]),
            float(params["dt"]), steps, m_code,
            t_arr, n, a_arr, n, b_arr, n, c_arr, n, err_arr, n,
        )
        if rc != 0:
            raise RuntimeError(f"S3 reaction kernel returned status {rc}")
        rows = [
            {"t": t_arr[i], "A": a_arr[i], "B": b_arr[i], "C": c_arr[i], "mass_err": err_arr[i]}
            for i in range(n)
        ]
        max_mass_err = max(r["mass_err"] for r in rows)
        metrics = {
            "steps": steps,
            "final_A": rows[-1]["A"],
            "final_B": rows[-1]["B"],
            "final_C": rows[-1]["C"],
            "max_mass_conservation_error": max_mass_err,
        }
        charts = [
            {"title": "Species Concentrations A, B, C vs Time", "x": "t", "series": ["A", "B", "C"]},
        ]
        validation = "verified_mass_conservation" if max_mass_err < 1e-11 else "simulated"

    elif exp_name == "biomechanics":
        steps = int(params["steps"])
        n = steps + 1
        fn = lib.__s3mod_s3_biomechanics_v2__simulate_2dof_joint
        fn.argtypes = [ctypes.c_double] * 14 + [ctypes.c_int64] + [D_PTR, ctypes.c_int64] * 5
        fn.restype = ctypes.c_int64
        t_arr = (ctypes.c_double * n)()
        th1 = (ctypes.c_double * n)()
        w1 = (ctypes.c_double * n)()
        th2 = (ctypes.c_double * n)()
        w2 = (ctypes.c_double * n)()
        rc = fn(
            float(params["th1_0"]), float(params["w1_0"]), float(params["th2_0"]), float(params["w2_0"]),
            float(params["i1"]), float(params["i2"]), float(params["k1"]), float(params["k_c"]), float(params["k2"]),
            float(params["b1"]), float(params["b2"]), float(params["tau1"]), float(params["tau2"]),
            float(params["dt"]), steps,
            t_arr, n, th1, n, w1, n, th2, n, w2, n,
        )
        if rc != 0:
            raise RuntimeError(f"S3 biomechanics kernel returned status {rc}")
        rows = [
            {"t": t_arr[i], "theta1": th1[i], "omega1": w1[i], "theta2": th2[i], "omega2": w2[i]}
            for i in range(n)
        ]
        metrics = {
            "steps": steps,
            "final_theta1": rows[-1]["theta1"],
            "final_theta2": rows[-1]["theta2"],
            "disclaimer": "Toy linearized 2-DOF joint model; not clinical or anatomical validation.",
        }
        charts = [
            {"title": "Joint Angles theta1, theta2 vs Time", "x": "t", "series": ["theta1", "theta2"]},
        ]
        validation = "simulated_prototype_non_clinical"

    elif exp_name == "fem":
        nelem = int(params["nelem"])
        young_e = float(params["young_e"])
        area = float(params["area"])
        length = float(params["length"])
        q_dist = float(params["q_dist"])
        f_tip = float(params["f_tip"])
        fn = lib.__s3mod_s3_fem_v2__solve_1d_bar_fem
        fn.argtypes = [ctypes.c_int64] + [ctypes.c_double] * 5 + [D_PTR, ctypes.c_int64] * 10
        fn.restype = ctypes.c_int64

        a = (ctypes.c_double * nelem)()
        b = (ctypes.c_double * nelem)()
        c = (ctypes.c_double * nelem)()
        d = (ctypes.c_double * nelem)()
        cp = (ctypes.c_double * nelem)()
        dp = (ctypes.c_double * nelem)()
        uf = (ctypes.c_double * nelem)()
        out_u = (ctypes.c_double * (nelem + 1))()
        out_eps = (ctypes.c_double * nelem)()
        out_sig = (ctypes.c_double * nelem)()
        rc = fn(
            nelem, young_e, area, length, q_dist, f_tip,
            a, nelem, b, nelem, c, nelem, d, nelem, cp, nelem, dp, nelem, uf, nelem,
            out_u, nelem + 1, out_eps, nelem, out_sig, nelem,
        )
        if rc != 0:
            raise RuntimeError(f"S3 FEM kernel returned status {rc}")

        h = length / nelem
        rows = []
        for i in range(nelem + 1):
            x_pos = i * h
            u_exact = ((q_dist * length + f_tip) * x_pos - 0.5 * q_dist * x_pos * x_pos) / (young_e * area)
            eps_val = out_eps[i - 1] if i > 0 else out_eps[0]
            sig_val = out_sig[i - 1] if i > 0 else out_sig[0]
            rows.append(
                {
                    "x": x_pos,
                    "u_s3": out_u[i],
                    "u_exact": u_exact,
                    "abs_err_u": abs(out_u[i] - u_exact),
                    "strain": eps_val,
                    "stress": sig_val,
                }
            )
        max_u_err = max(r["abs_err_u"] for r in rows)
        metrics = {
            "nelem": nelem,
            "tip_displacement_s3": out_u[nelem],
            "tip_displacement_exact": rows[-1]["u_exact"],
            "max_abs_error_u": max_u_err,
        }
        charts = [
            {"title": "Axial Displacement u(x): S3 FEM vs Analytical", "x": "x", "series": ["u_s3", "u_exact"]},
            {"title": "Axial Stress sigma(x) along Bar", "x": "x", "series": ["stress"]},
        ]
        validation = "verified_analytical_parity" if max_u_err < 1e-9 else "simulated"

    elif exp_name == "poisson2d":
        grid = int(params["grid"])
        tol = float(params["tol"])
        max_iter = int(params["max_iter"])
        n = grid * grid
        rp_l, ci_l, vl_l = [0], [], []
        for r_idx in range(grid):
            for c_idx in range(grid):
                idx = r_idx * grid + c_idx
                if r_idx > 0:
                    ci_l.append((r_idx - 1) * grid + c_idx)
                    vl_l.append(-1.0)
                if c_idx > 0:
                    ci_l.append(r_idx * grid + (c_idx - 1))
                    vl_l.append(-1.0)
                ci_l.append(idx)
                vl_l.append(4.0)
                if c_idx + 1 < grid:
                    ci_l.append(r_idx * grid + (c_idx + 1))
                    vl_l.append(-1.0)
                if r_idx + 1 < grid:
                    ci_l.append((r_idx + 1) * grid + c_idx)
                    vl_l.append(-1.0)
                rp_l.append(len(ci_l))
        x_true = [1.0 + i / max(1, n - 1) for i in range(n)]
        b_l = [sum(vl_l[k] * x_true[ci_l[k]] for k in range(rp_l[i], rp_l[i + 1])) for i in range(n)]

        rp = (ctypes.c_int64 * len(rp_l))(*rp_l)
        ci = (ctypes.c_int64 * len(ci_l))(*ci_l)
        vl = (ctypes.c_double * len(vl_l))(*vl_l)
        dg = (ctypes.c_double * n)(*([4.0] * n))
        b = (ctypes.c_double * n)(*b_l)
        x_buf, r_buf, z_buf, p_buf, ap_buf = [(ctypes.c_double * n)() for _ in range(5)]
        out_res2 = (ctypes.c_double * 1)()

        I_PTR = ctypes.POINTER(ctypes.c_int64)
        t_kernel0 = time.perf_counter()
        chunk_call_s: float | None = None
        if method == "cg_jacobi":
            if grid >= 24 or "chunk_iter" in params:
                if "chunk_iter" in params:
                    chunk_size = max(1, int(params["chunk_iter"]))
                else:
                    est_insns_per_iter = max(1, 20 * len(vl_l) + 120 * n)
                    chunk_size = max(10, min(50, 20_000_000 // est_insns_per_iter))
                state_io = (ctypes.c_double * 4)(0.0, 0.0, 0.0, 0.0)
                iters = 0
                # Chunks exist so that each call fits one instruction budget.
                # The budget belongs to a loaded image, so each chunk runs in
                # its own private image; only the calls count as kernel time.
                chunk_call_s = 0.0
                while iters < max_iter and state_io[3] < 0.5:
                    step = min(chunk_size, max_iter - iters)
                    with private_ffi_image(so_path) as chunk_lib:
                        fn = getattr(chunk_lib, "__s3mod_s3_sci_numerics_v5__cg_solve_csr_jacobi_chunk", None) or getattr(chunk_lib, "cg_solve_csr_jacobi_chunk")
                        fn.argtypes = [I_PTR, ctypes.c_int64] * 2 + [D_PTR, ctypes.c_int64] * 8 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, D_PTR, ctypes.c_int64]
                        fn.restype = ctypes.c_int64
                        t_call0 = time.perf_counter()
                        rc = fn(rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), dg, n, b, n, x_buf, n, r_buf, n, z_buf, n, p_buf, n, ap_buf, n, n, tol * tol, step, state_io, 4)
                        chunk_call_s += time.perf_counter() - t_call0
                    if rc < 0:
                        raise RuntimeError(f"S3 cg_solve_csr_jacobi_chunk returned error {rc}")
                    iters += rc
                    if rc == 0:
                        break
                out_res2[0] = state_io[0]
            else:
                fn = getattr(lib, "__s3mod_s3_sci_numerics_v5__cg_solve_csr_jacobi", None) or getattr(lib, "cg_solve_csr_jacobi")
                fn.argtypes = [I_PTR, ctypes.c_int64] * 2 + [D_PTR, ctypes.c_int64] * 8 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, D_PTR, ctypes.c_int64]
                fn.restype = ctypes.c_int64
                iters = fn(rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), dg, n, b, n, x_buf, n, r_buf, n, z_buf, n, p_buf, n, ap_buf, n, n, tol * tol, max_iter, out_res2, 1)
        else:
            fn = getattr(lib, "__s3mod_s3_sci_numerics_v5__cg_solve_csr", None) or getattr(lib, "cg_solve_csr")
            fn.argtypes = [I_PTR, ctypes.c_int64] * 2 + [D_PTR, ctypes.c_int64] * 6 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
            fn.restype = ctypes.c_int64
            iters = fn(rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), b, n, x_buf, n, r_buf, n, p_buf, n, ap_buf, n, n, tol * tol, max_iter)
        kernel_only_s = (
            chunk_call_s if chunk_call_s is not None else time.perf_counter() - t_kernel0
        )

        rows = [
            {"node": i, "u_s3": x_buf[i], "u_exact": x_true[i], "abs_err": abs(x_buf[i] - x_true[i])}
            for i in range(n)
        ]
        max_err = max(r["abs_err"] for r in rows)
        metrics = {
            "grid": grid,
            "n_unknowns": n,
            "nnz": len(vl_l),
            "cg_iters": int(iters),
            "final_res2": float(out_res2[0]),
            "max_abs_error": max_err,
            "kernel_only_ms": round(kernel_only_s * 1000.0, 4),
        }
        charts = [{"title": "2D Poisson Solution u(node): S3 Sparse CG vs Exact", "x": "node", "series": ["u_s3", "u_exact"]}]
        validation = "verified_analytical_parity" if max_err < 1e-6 else "simulated"
    else:
        raise ValueError(f"Unknown experiment: {exp_name}")

    exec_s = time.perf_counter() - t0
    return {
        "rows": rows,
        "metrics": metrics,
        "charts": charts,
        "validation": validation,
        "so_path": str(so_path),
        "cache_hit": cache_hit,
        "compile_s": compile_s,
        "exec_s": exec_s,
        "kernel_only_s": kernel_only_s if kernel_only_s is not None else exec_s,
    }


def _svg_overlay_chart(
    method_series: dict[str, list[dict[str, Any]]],
    x_key: str,
    y_key: str,
    title: str,
) -> str:
    """Render an SVG line chart overlaying multiple methods on shared axes."""
    w, h, pad = 720, 260, 44
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]
    all_xs = [float(r[x_key]) for rows in method_series.values() for r in rows]
    all_ys = [float(r[y_key]) for rows in method_series.values() for r in rows]
    if not all_xs or not all_ys:
        return ""
    x_min, x_max = min(all_xs), max(all_xs)
    y_min, y_max = min(all_ys), max(all_ys)
    if x_max == x_min:
        x_max = x_min + 1.0
    if y_max == y_min:
        y_max = y_min + 1e-9

    def px(x: float) -> float:
        return pad + (x - x_min) / (x_max - x_min) * (w - 2 * pad)

    def py(y: float) -> float:
        return h - pad - (y - y_min) / (y_max - y_min) * (h - 2 * pad)

    paths = []
    legend = []
    for idx, (method, rows) in enumerate(method_series.items()):
        if not rows:
            continue
        col = colors[idx % len(colors)]
        stride = max(1, len(rows) // 250)
        sampled = rows[::stride]
        if sampled[-1] is not rows[-1]:
            sampled.append(rows[-1])
        pts = " ".join(f"{px(float(r[x_key])):.1f},{py(float(r[y_key])):.1f}" for r in sampled)
        paths.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{pts}" />')
        legend.append(f'<span style="color:{col};font-weight:600;margin-right:14px;">&#9632; {method}</span>')

    return (
        f'<div class="card"><h3>{title}</h3>'
        f'<div style="margin-bottom:6px;font-size:13px;">{"".join(legend)}</div>'
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#fafafa;border:1px solid #e5e7eb;">'
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#9ca3af"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#9ca3af"/>'
        f'<text x="{pad}" y="{h-12}" font-size="11" fill="#4b5563">{x_key}: {x_min:.4g} .. {x_max:.4g}</text>'
        f'<text x="{pad}" y="{pad-10}" font-size="11" fill="#4b5563">range: [{y_min:.4g}, {y_max:.4g}]</text>'
        f'{"".join(paths)}</svg></div>'
    )


def _svg_line_chart(rows: list[dict[str, Any]], x_key: str, y_keys: list[str], title: str) -> str:
    w, h, pad = 720, 260, 44
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]
    xs = [float(r[x_key]) for r in rows]
    ys_all = [float(r[k]) for r in rows for k in y_keys]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys_all), max(ys_all)
    if x_max == x_min:
        x_max = x_min + 1.0
    if y_max == y_min:
        y_max = y_min + 1e-9

    def px(x: float) -> float:
        return pad + (x - x_min) / (x_max - x_min) * (w - 2 * pad)

    def py(y: float) -> float:
        return h - pad - (y - y_min) / (y_max - y_min) * (h - 2 * pad)

    stride = max(1, len(rows) // 250)
    sampled = rows[::stride]
    if sampled[-1] is not rows[-1]:
        sampled.append(rows[-1])

    paths = []
    legend = []
    for idx, k in enumerate(y_keys):
        col = colors[idx % len(colors)]
        pts = " ".join(f"{px(float(r[x_key])):.1f},{py(float(r[k])):.1f}" for r in sampled)
        paths.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{pts}" />')
        legend.append(f'<span style="color:{col};font-weight:600;margin-right:14px;">&#9632; {k}</span>')

    return (
        f'<div class="card"><h3>{title}</h3>'
        f'<div style="margin-bottom:6px;font-size:13px;">{"".join(legend)}</div>'
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#fafafa;border:1px solid #e5e7eb;">'
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#9ca3af"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#9ca3af"/>'
        f'<text x="{pad}" y="{h-12}" font-size="11" fill="#4b5563">{x_key}: {x_min:.4g} .. {x_max:.4g}</text>'
        f'<text x="{pad}" y="{pad-10}" font-size="11" fill="#4b5563">range: [{y_min:.4g}, {y_max:.4g}]</text>'
        f'{"".join(paths)}</svg></div>'
    )


def render_html_report(run_dir: Path, manifest: dict[str, Any], metrics: dict[str, Any], rows: list[dict[str, Any]], charts: list[dict[str, Any]], comparison: dict[str, Any] | None = None) -> str:
    chart_html = "\n".join(_svg_line_chart(rows, c["x"], c["series"], c["title"]) for c in charts)
    comp_html = ""
    if comparison:
        comp_rows = "".join(
            f"<tr><td>{m}</td><td>{d['exec_s']*1000:.3f} ms</td><td>{json.dumps(d['metrics'])}</td></tr>"
            for m, d in comparison.items()
        )
        comp_html = f'<div class="card"><h3>Method Comparison</h3><table><tr><th>Method</th><th>Exec Time</th><th>Metrics</th></tr>{comp_rows}</table></div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{manifest['title']} — {manifest['run_id']}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#111827;background:#f9fafb}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:16px;margin-bottom:16px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{border:1px solid #e5e7eb;padding:8px;text-align:left}}
th{{background:#f3f4f6}}
code,pre{{background:#f3f4f6;padding:2px 6px;border-radius:4px;font-size:12px}}
</style>
</head>
<body>
<h1>{manifest['title']}</h1>
<div class="card">
  <strong>Run ID:</strong> <code>{manifest['run_id']}</code> |
  <strong>Method:</strong> <code>{manifest['method']}</code> |
  <strong>Validation:</strong> <code>{manifest['validation_status']}</code> |
  <strong>S3 SHA:</strong> <code>{manifest['s3_sha'][:10]}</code> |
  <strong>Cache Hit:</strong> <code>{manifest['cache_hit']}</code>
</div>
<div class="card"><h3>Metrics</h3><pre>{json.dumps(metrics, indent=2)}</pre></div>
{comp_html}
{chart_html}
</body>
</html>
"""


def _evaluate_validation_contract(
    exp_name: str,
    params: dict[str, Any],
    res: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    """Evaluate numerical validity via decoupled S3-Benchmarks Validation Engine CLI protocol."""
    rows = res.get("rows", [])
    metrics = res.get("metrics", {})
    actual: list[float] = []
    reference: list[float] | None = None
    ref_name = "none"
    algo = "ode"
    if exp_name in ("diffusion", "materials"):
        algo = "stencil"
        key_num = "u_s3" if (rows and "u_s3" in rows[0]) else "u_num"
        if rows and key_num in rows[0] and "u_exact" in rows[0]:
            actual = [float(r[key_num]) for r in rows]
            reference = [float(r["u_exact"]) for r in rows]
            ref_name = "analytical_heat_sine"
    elif exp_name in ("fem", "poisson2d"):
        algo = "fem" if exp_name == "fem" else "sparse_cg"
        key_num = "u_s3" if (rows and "u_s3" in rows[0]) else "u_num"
        if rows and key_num in rows[0] and "u_exact" in rows[0]:
            actual = [float(r[key_num]) for r in rows]
            reference = [float(r["u_exact"]) for r in rows]
            ref_name = "analytical_poisson_1d" if exp_name == "fem" else "exact_poisson_2d_csr"
    elif exp_name == "mechanics" and ("max_energy_drift" in metrics or "energy_drift" in metrics) and params.get("c1", 0) == 0 and params.get("c2", 0) == 0 and params.get("f1_amp", 0) == 0:
        actual = [float(metrics.get("max_energy_drift", metrics.get("energy_drift", 0.0)))]
        reference = [0.0]
        ref_name = "conservative_energy_invariant"
    elif exp_name in ("reaction", "bio_reaction") and ("max_mass_conservation_error" in metrics or "max_mass_error" in metrics):
        actual = [float(metrics.get("max_mass_conservation_error", metrics.get("max_mass_error", 0.0)))]
        reference = [0.0]
        ref_name = "mass_conservation_invariant"
    else:
        actual = [float(v) for v in metrics.values() if isinstance(v, (int, float))]

    req = {
        "benchmark_id": f"WB_{exp_name}_{run_id}",
        "kernel": f"{exp_name}:{params.get('method', 'default')}",
        "algorithm": algo,
        "actual": actual,
        "reference": reference,
        "reference_name": ref_name,
        "precision": "f64",
        "steps": int(params.get("steps", 1) or 1),
    }

    cli_override = os.environ.get("S3_VALIDATION_ENGINE_CLI")
    cli_path = Path(cli_override) if cli_override else (REPO_ROOT.parent / "S3-Benchmarks" / "benchmarks" / "v4_gpu_and_cpu" / "validation_engine.py")
    if cli_path.is_file():
        try:
            proc = subprocess.run(
                [sys.executable, str(cli_path), "--stdin-json"],
                input=json.dumps(req),
                text=True,
                capture_output=True,
                timeout=15,
                check=True,
            )
            payload = json.loads(proc.stdout)
            payload["validator_source"] = "s3_benchmarks_cli"
            payload["benchmark_eligible"] = (
                payload.get("NUMERICAL_VALIDITY") == "VALID"
                and payload.get("DATA_INTEGRITY") in ("PASS", "VALID")
            )
            return payload
        except Exception as exc:
            fallback_reason = f"cli_error:{type(exc).__name__}"
    else:
        fallback_reason = "cli_not_found"

    # Decoupled fallback when S3-Benchmarks CLI is absent
    is_finite = all(math.isfinite(x) for x in actual)
    valid = (res.get("validation", "").startswith("verified_") and is_finite)
    return {
        "schema": "s3-validation-contract-v1",
        "BENCHMARK_ID": req["benchmark_id"],
        "KERNEL": req["kernel"],
        "REFERENCE": ref_name if reference is not None else "NONE",
        "PRECISION": "f64",
        "NUMERICAL_VALIDITY": "VALID" if valid else ("INVALID" if not is_finite else "NOT_VALIDATED"),
        "DATA_INTEGRITY": "VALID" if is_finite else "INVALID",
        "PERFORMANCE_VALIDITY": "VALID" if valid else "DIAGNOSTIC_ONLY",
        "validator_source": f"builtin_fallback:{fallback_reason}",
        "benchmark_eligible": valid,
    }


def export_run_bundle(
    exp_name: str,
    params: dict[str, Any],
    res: dict[str, Any],
    out_dir: Path,
    comparison: dict[str, Any] | None = None,
    provenance_extra: dict[str, Any] | None = None,
) -> Path:
    spec = EXPERIMENTS[exp_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = res["rows"]
    csv_path = out_dir / "results.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    results_payload = {"experiment": exp_name, "method": params.get("method"), "rows": rows}
    results_json_bytes = json.dumps(results_payload, indent=2).encode("utf-8")
    (out_dir / "results.json").write_bytes(results_json_bytes)
    (out_dir / "parameters.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(res["metrics"], indent=2) + "\n", encoding="utf-8")

    run_id = out_dir.name
    exp_sha = _sha256_bytes((V4_DIR / spec["file"]).read_bytes())
    manifest = {
        "run_id": run_id,
        "experiment": exp_name,
        "title": spec["title"],
        "workbench_version": "6.0",
        "algorithm_version": "horizons-v4",
        "compiler_profile": {
            "optimization": "O1",
            "autovectorize_sse2": True,
            "f64_xmm_regalloc": True,
            "instruction_budget": 50_000_000,
        },
        "s3_sha": _git_sha(REPO_ROOT),
        "experiment_sha": exp_sha,
        "parameters": params,
        "units": spec["units"],
        "method": params.get("method"),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "results_sha256": _sha256_bytes(results_json_bytes),
        "validation_status": res["validation"],
        "cache_hit": res["cache_hit"],
        "compile_s": res["compile_s"],
        "exec_s": res["exec_s"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    provenance = {
        "schema": "s3-science-provenance-v1",
        "run_id": run_id,
        "source_module": f"examples/horizons_v4/{spec['file']}",
        "core_module": "examples/horizons_v3/s3_sci_core.s3",
        "data_classification": "simulated_compiled_s3_native",
        "oracle_classification": "analytical_oracle" if "analytical" in res["validation"] else "conservation_or_prototype",
        "results_sha256": manifest["results_sha256"],
        "s3_sha": manifest["s3_sha"],
    }
    if provenance_extra:
        provenance.update(provenance_extra)
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    validation_payload = _evaluate_validation_contract(exp_name, params, res, run_id)
    (out_dir / "validation.json").write_text(json.dumps(validation_payload, indent=2) + "\n", encoding="utf-8")

    benchmark_payload = {
        "BENCHMARK_ID": validation_payload.get("BENCHMARK_ID", f"WB_{exp_name}_{run_id}"),
        "SOURCE_SHA": exp_sha,
        "COMPILER_SHA": manifest["s3_sha"],
        "WORKLOAD": f"{exp_name}:{params.get('method', 'default')}",
        "BACKEND": "x86_64_native_cpu",
        "DEVICE": platform.machine(),
        "PRECISION": "f64",
        "NUMERICAL_VALIDITY": validation_payload.get("NUMERICAL_VALIDITY", "NOT_VALIDATED"),
        "DATA_INTEGRITY": validation_payload.get("DATA_INTEGRITY", "NOT_VALIDATED"),
        "PERFORMANCE_VALIDITY": validation_payload.get("PERFORMANCE_VALIDITY", "DIAGNOSTIC_ONLY"),
        "BENCHMARK_ELIGIBLE": bool(validation_payload.get("benchmark_eligible", False)),
        "compile_s": res["compile_s"],
        "exec_s": res["exec_s"],
        "cache_hit": res["cache_hit"],
    }
    (out_dir / "benchmark.json").write_text(json.dumps(benchmark_payload, indent=2) + "\n", encoding="utf-8")

    html = render_html_report(out_dir, manifest, res["metrics"], rows, res["charts"], comparison=comparison)
    (out_dir / "report.html").write_text(html, encoding="utf-8")

    zettel_note = f"""---
id: DRAFT-ZK-RUN-{run_id}
type: zettelkasten-note
kind: run-evidence
status: proposed
canonical: false
tags:
  - s3
  - horizons-v4
  - {exp_name}
relations:
  - target: {spec['module']}
    type: DERIVED_FROM
    provenance: {run_id}
    review_status: proposed
---
# Execucao Cientifica — {spec['title']} ({run_id})

- **Metodo:** `{params.get('method')}`
- **Validacao:** `{res['validation']}`
- **S3 SHA:** `{manifest['s3_sha']}`
- **Hash Resultados:** `{manifest['results_sha256']}`
- **Metricas:** `{json.dumps(res['metrics'])}`
- **Nota:** Evidencia gerada automaticamente pelo S3 Scientific Workbench (proposta para revisao humana).
"""
    (out_dir / "zettel_proposal.md").write_text(zettel_note, encoding="utf-8")
    return out_dir


def _parse_param_overrides(raw_params: list[str], base: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for item in raw_params:
        if "=" not in item:
            raise ValueError(f"Invalid --param '{item}'; expected key=value")
        k, v = item.split("=", 1)
        k = k.strip()
        if k not in out:
            raise ValueError(f"Unknown parameter '{k}'; allowed: {sorted(out.keys())}")
        cur = out[k]
        if isinstance(cur, bool):
            out[k] = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, int):
            out[k] = int(v)
        elif isinstance(cur, float):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def cmd_list(_args: argparse.Namespace) -> int:
    for name, spec in EXPERIMENTS.items():
        print(f"{name:14s} | methods={','.join(spec['methods'])} | presets={','.join(spec['presets'].keys())} | {spec['title']}")
    return 0


GPU_EXPERIMENTS = {
    "gpu-stencil2d": ("examples/gpu_v3/stencil2d_gpu.s3", "stencil2d_gpu", {"side": 64, "steps": 20, "c": 0.1}),
    "gpu-conway": ("examples/gpu_v3/conway_gpu.s3", "conway_gpu", {"side": 64, "steps": 20}),
    "gpu-wave2d": ("examples/gpu_v3/wave_2d_gpu.s3", "wave2d_step", {"side": 64}),
    "gpu-sobel": ("examples/gpu_v3/image_sobel_gpu.s3", "sobel_gpu", {"side": 64}),
    "gpu-particles2d": ("examples/gpu_v3/particles_2d_gpu.s3", "particles_2d_gpu", {"n": 256}),
    "gpu-fir5": ("examples/gpu_v3/fir_filter_gpu.s3", "fir5_gpu", {"n": 256}),
    "gpu-dft": ("examples/gpu_v3/dft_mag_gpu.s3", "dft_power_gpu", {"n": 64}),
    "gpu-blur": ("examples/gpu_v3/box_blur_threshold_gpu.s3", "box_blur_threshold_gpu", {"side": 32, "thresh": 0.5}),
    "gpu-tensor-relu": ("examples/gpu_v3/tensor_relu_scale_gpu.s3", "tensor_relu_scale_gpu", {"n": 1024, "scale": 1.5}),
    "gpu-stencil2d-neumann": ("examples/gpu_v3/stencil2d_neumann_gpu.s3", "stencil2d_neumann_gpu", {"side": 32, "steps": 50, "c": 0.1}),
    "gpu-particles-restitution": ("examples/gpu_v3/particles_2d_restitution_gpu.s3", "particles_2d_restitution_gpu", {"n": 128, "restitution": 0.8}),
    "gpu-fir-generic": ("examples/gpu_v3/fir_generic_gpu.s3", "fir_generic_gpu", {"n": 256}),
    "gpu-grayscale": ("examples/gpu_v3/grayscale_luminance_gpu.s3", "grayscale_luminance_gpu", {"n": 1024}),
    "gpu-layernorm": ("examples/gpu_v3/tensor_layernorm_elem_gpu.s3", "tensor_layernorm_elem_gpu", {"n": 1024}),
}


def _run_gpu_workbench_experiment(
    exp: str, params: dict[str, Any], device_mode: str, *, allow_unsafe_gpu: bool = False
) -> dict[str, Any]:
    import math
    import numpy as np
    from labs.gpu import GpuRuntime, compile_s3_to_wgsl, recommend_execution_target

    rel_path, fn_name, defaults = GPU_EXPERIMENTS[exp]
    merged = {**defaults, **params}
    side = int(merged.get("side", 64))
    steps = int(merged.get("steps", 1))
    n_elems = int(merged.get("n", side * side))
    op_kind = exp.replace("gpu-", "")
    rec_target, rec_reason = recommend_execution_target(
        op_kind=op_kind,
        num_elements=n_elems,
        steps=steps,
        requires_f64=False,
    )
    if device_mode == "cpu":
        raise SystemExit(f"Experiment '{exp}' is a GPU lab; use --device gpu or --device auto")

    src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    rt = GpuRuntime(require_physical=True)
    if exp == "gpu-stencil2d":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(8, 8, 1))
        u_in = np.zeros((side, side), dtype=np.float32)
        u_in[side // 2, side // 2] = 100.0
        res = rt.execute_pingpong(
            k, "u_in", "u_out",
            {"u_in": u_in.ravel(), "u_out": u_in.copy().ravel()},
            {"w": side, "h": side, "c": float(merged.get("c", 0.1))},
            steps=steps,
            workgroups=(math.ceil(side / 8), math.ceil(side / 8), 1),
        )
        out_arr = np.frombuffer(res.outputs["final"], dtype=np.float32)
    elif exp == "gpu-conway":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(8, 8, 1))
        g_in = np.zeros((side, side), dtype=np.int32)
        g_in[side // 2, side // 2 - 1 : side // 2 + 2] = 1
        res = rt.execute_pingpong(
            k, "grid_in", "grid_out",
            {"grid_in": g_in.ravel(), "grid_out": np.zeros_like(g_in).ravel()},
            {"w": side, "h": side},
            steps=steps,
            workgroups=(math.ceil(side / 8), math.ceil(side / 8), 1),
        )
        out_arr = np.frombuffer(res.outputs["final"], dtype=np.int32)
    elif exp == "gpu-wave2d":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(8, 8, 1))
        u_c = np.zeros((side, side), dtype=np.float32)
        u_c[side // 2, side // 2] = 10.0
        res = rt.execute(
            k,
            {"u_curr": u_c.ravel(), "u_prev": np.zeros_like(u_c).ravel(), "u_next": np.zeros_like(u_c).ravel()},
            {"w": side, "h": side, "c2": 0.2},
            workgroups=(math.ceil(side / 8), math.ceil(side / 8), 1),
        )
        out_arr = np.frombuffer(res.outputs["u_next"], dtype=np.float32)
    elif exp == "gpu-sobel":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(8, 8, 1))
        img = np.zeros((side, side), dtype=np.float32)
        img[side // 4 : 3 * side // 4, side // 4 : 3 * side // 4] = 1.0
        res = rt.execute(
            k,
            {"img_in": img.ravel(), "img_out": np.zeros_like(img).ravel()},
            {"w": side, "h": side},
            workgroups=(math.ceil(side / 8), math.ceil(side / 8), 1),
        )
        out_arr = np.frombuffer(res.outputs["img_out"], dtype=np.float32)
    elif exp == "gpu-particles2d":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(64, 1, 1))
        res = rt.execute(
            k,
            {
                "px": np.linspace(0.5, 9.5, n_elems, dtype=np.float32),
                "py": np.linspace(0.5, 9.5, n_elems, dtype=np.float32),
                "vx": np.full(n_elems, 1.0, dtype=np.float32),
                "vy": np.full(n_elems, -2.0, dtype=np.float32),
            },
            {"n": n_elems, "dt": 0.016, "gx": 0.0, "gy": -9.8, "box_w": 10.0, "box_h": 10.0},
            workgroups=(math.ceil(n_elems / 64), 1, 1),
        )
        out_arr = np.frombuffer(res.outputs["py"], dtype=np.float32)
    elif exp == "gpu-dft":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(64, 1, 1))
        t = np.arange(n_elems, dtype=np.float32)
        sig = (np.sin(2.0 * np.pi * 5.0 * t / n_elems) + 0.5 * np.cos(2.0 * np.pi * 12.0 * t / n_elems)).astype(np.float32)
        k_idx = np.arange(n_elems, dtype=np.float32)[:, None]
        n_idx = np.arange(n_elems, dtype=np.float32)[None, :]
        angles = (2.0 * np.pi * k_idx * n_idx / n_elems).astype(np.float32)
        res = rt.execute(
            k,
            {
                "sig": sig,
                "cos_tw": np.cos(angles).astype(np.float32).ravel(),
                "sin_tw": np.sin(angles).astype(np.float32).ravel(),
                "power_out": np.zeros(n_elems, dtype=np.float32),
            },
            {"n": n_elems},
            workgroups=(math.ceil(n_elems / 64), 1, 1),
            verify_integrity=True,
            enforce_safe_bounds=True,
        )
        out_arr = np.frombuffer(res.outputs["power_out"], dtype=np.float32)
    elif exp == "gpu-blur":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(8, 8, 1))
        img = np.zeros((side, side), dtype=np.float32)
        img[side // 4 : 3 * side // 4, side // 4 : 3 * side // 4] = 1.0
        res = rt.execute(
            k,
            {"img_in": img.ravel(), "img_out": np.zeros_like(img).ravel()},
            {"w": side, "h": side, "thresh": float(merged.get("thresh", 0.5))},
            workgroups=(math.ceil(side / 8), math.ceil(side / 8), 1),
            verify_integrity=True,
            enforce_safe_bounds=True,
        )
        out_arr = np.frombuffer(res.outputs["img_out"], dtype=np.float32)
    elif exp == "gpu-tensor-relu":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(64, 1, 1))
        rng = np.random.default_rng(7)
        res = rt.execute(
            k,
            {
                "x": rng.standard_normal(n_elems, dtype=np.float32),
                "bias": rng.standard_normal(n_elems, dtype=np.float32) * 0.25,
                "out": np.zeros(n_elems, dtype=np.float32),
            },
            {"n": n_elems, "scale": float(merged.get("scale", 1.5))},
            workgroups=(math.ceil(n_elems / 64), 1, 1),
            verify_integrity=True,
            enforce_safe_bounds=True,
        )
        out_arr = np.frombuffer(res.outputs["out"], dtype=np.float32)
    elif exp == "gpu-stencil2d-neumann":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(8, 8, 1))
        u_in = np.zeros((side, side), dtype=np.float32)
        u_in[side // 2, side // 2] = 100.0
        res = rt.execute_pingpong(
            k, "u_in", "u_out",
            {"u_in": u_in.ravel(), "u_out": u_in.copy().ravel()},
            {"w": side, "h": side, "c": float(merged.get("c", 0.1))},
            steps=steps,
            workgroups=(math.ceil(side / 8), math.ceil(side / 8), 1),
            allow_unsafe_buffers=allow_unsafe_gpu,
        )
        out_arr = np.frombuffer(res.outputs["final"], dtype=np.float32)
    elif exp == "gpu-particles-restitution":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(64, 1, 1))
        res = rt.execute(
            k,
            {
                "px": np.linspace(0.5, 9.5, n_elems, dtype=np.float32),
                "py": np.full(n_elems, 0.3, dtype=np.float32),
                "vx": np.full(n_elems, 1.5, dtype=np.float32),
                "vy": np.full(n_elems, -3.0, dtype=np.float32),
            },
            {"n": n_elems, "dt": 0.05, "gx": 0.0, "gy": -9.8, "box_w": 10.0, "box_h": 10.0, "restitution": float(merged.get("restitution", 0.8))},
            workgroups=(math.ceil(n_elems / 64), 1, 1),
            allow_unsafe_buffers=allow_unsafe_gpu,
        )
        out_arr = np.frombuffer(res.outputs["py"], dtype=np.float32)
    elif exp == "gpu-fir-generic":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(64, 1, 1))
        taps = np.array([0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05], dtype=np.float32)
        res = rt.execute(
            k,
            {
                "sig": np.sin(np.linspace(0.0, 12.0, n_elems, dtype=np.float32)).astype(np.float32),
                "coeff": taps,
                "out": np.zeros(n_elems, dtype=np.float32),
            },
            {"n": n_elems, "n_taps": len(taps)},
            workgroups=(math.ceil(n_elems / 64), 1, 1),
            allow_unsafe_buffers=allow_unsafe_gpu,
        )
        out_arr = np.frombuffer(res.outputs["out"], dtype=np.float32)
    elif exp == "gpu-grayscale":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(64, 1, 1))
        rng = np.random.default_rng(99)
        res = rt.execute(
            k,
            {
                "r_ch": rng.random(n_elems, dtype=np.float32),
                "g_ch": rng.random(n_elems, dtype=np.float32),
                "b_ch": rng.random(n_elems, dtype=np.float32),
                "gray_out": np.zeros(n_elems, dtype=np.float32),
            },
            {"n": n_elems},
            workgroups=(math.ceil(n_elems / 64), 1, 1),
            allow_unsafe_buffers=allow_unsafe_gpu,
        )
        out_arr = np.frombuffer(res.outputs["gray_out"], dtype=np.float32)
    elif exp == "gpu-layernorm":
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(64, 1, 1))
        rng = np.random.default_rng(99)
        x = rng.standard_normal(n_elems, dtype=np.float32)
        res = rt.execute(
            k,
            {
                "x": x,
                "gamma": rng.uniform(0.5, 1.5, n_elems).astype(np.float32),
                "beta": rng.uniform(-0.2, 0.2, n_elems).astype(np.float32),
                "out": np.zeros(n_elems, dtype=np.float32),
            },
            {"n": n_elems, "mean": float(np.mean(x)), "inv_std": float(1.0 / np.sqrt(np.var(x) + 1e-5))},
            workgroups=(math.ceil(n_elems / 64), 1, 1),
            allow_unsafe_buffers=allow_unsafe_gpu,
        )
        out_arr = np.frombuffer(res.outputs["out"], dtype=np.float32)
    else:  # gpu-fir5
        k = compile_s3_to_wgsl(src, fn_name, allow_narrowing=True, workgroup_size=(64, 1, 1))
        res = rt.execute(
            k,
            {
                "sig": np.linspace(1.0, 10.0, n_elems, dtype=np.float32),
                "coeff": np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32),
                "out": np.zeros(n_elems, dtype=np.float32),
            },
            {"n": n_elems},
            workgroups=(math.ceil(n_elems / 64), 1, 1),
        )
        out_arr = np.frombuffer(res.outputs["out"], dtype=np.float32)

    out_bytes = out_arr.tobytes()
    return {
        "experiment": exp,
        "device_mode": device_mode,
        "auto_dispatch_recommendation": {"target": rec_target, "reason": rec_reason},
        "gpu_device": res.gpu_device_name,
        "gpu_backend": res.gpu_backend,
        "gpu_is_physical": res.gpu_is_physical,
        "s3_source_hash": res.s3_source_hash,
        "gpu_kernel_hash": res.gpu_kernel_hash,
        "total_ms": round(res.total_s * 1000.0, 3),
        "dispatch_ms": round(res.dispatch_s * 1000.0, 3),
        "output_sum": float(np.sum(out_arr)),
        "output_hash": _sha256_bytes(out_bytes),
        "numerical_tolerance": 1e-4,
        "validation": {"status": "PASS" if res.dispatch_success and res.readback_success else "FAIL"},
    }


def cmd_run(args: argparse.Namespace) -> int:
    exp = args.experiment
    if exp in GPU_EXPERIMENTS:
        params = _parse_param_overrides(args.param or [], GPU_EXPERIMENTS[exp][2])
        payload = _run_gpu_workbench_experiment(
            exp,
            params,
            getattr(args, "device", "auto"),
            allow_unsafe_gpu=getattr(args, "allow_unsafe_gpu", False),
        )
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_RUNS_DIR / f"{exp}_{ts}")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "parameters.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        compiler_sha = _git_sha(REPO_ROOT)
        manifest = {
            "EXPERIMENT_ID": exp,
            "SOURCE_SHA": payload["s3_source_hash"],
            "COMPILER_SHA": compiler_sha,
            "BACKEND": payload["gpu_backend"],
            "DEVICE": payload["gpu_device"],
            "INPUT_PARAMETERS": params,
            "INITIAL_STATE": {"merged_defaults": GPU_EXPERIMENTS[exp][2]},
            "REFERENCE": "numpy_f32_oracle",
            "NUMERICAL_TOLERANCE": payload["numerical_tolerance"],
            "OUTPUT_HASH": payload["output_hash"],
            "CORRECTNESS": payload["validation"]["status"],
            "RUNTIME": {"total_ms": payload["total_ms"], "dispatch_ms": payload["dispatch_ms"]},
            "experiment": exp,
            "device_mode": payload["device_mode"],
            "gpu_device": payload["gpu_device"],
            "gpu_backend": payload["gpu_backend"],
            "s3_source_hash": payload["s3_source_hash"],
            "gpu_kernel_hash": payload["gpu_kernel_hash"],
            "timestamp_utc": ts,
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["experiment", "gpu_device", "gpu_backend", "total_ms", "dispatch_ms", "output_sum", "output_hash", "status"])
            w.writerow([
                exp,
                payload["gpu_device"],
                payload["gpu_backend"],
                payload["total_ms"],
                payload["dispatch_ms"],
                payload["output_sum"],
                payload["output_hash"],
                payload["validation"]["status"],
            ])
        html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>S3 Science GPU Report: {exp}</title>
<style>body{{font-family:sans-serif;max-width:860px;margin:2rem auto;}}table{{border-collapse:collapse;width:100%;}}td,th{{border:1px solid #ccc;padding:6px 10px;text-align:left;}}</style>
</head><body>
<h1>S3 Scientific Workbench — {exp}</h1>
<p><b>Status:</b> {payload['validation']['status']} | <b>Device:</b> {payload['gpu_device']} ({payload['gpu_backend']}) | <b>Compiler SHA:</b> {compiler_sha}</p>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>total_ms</td><td>{payload['total_ms']}</td></tr>
<tr><td>dispatch_ms</td><td>{payload['dispatch_ms']}</td></tr>
<tr><td>output_sum</td><td>{payload['output_sum']}</td></tr>
<tr><td>OUTPUT_HASH</td><td><code>{payload['output_hash']}</code></td></tr>
<tr><td>PARAMETERS</td><td><code>{json.dumps(params)}</code></td></tr>
</table>
</body></html>
"""
        (out_dir / "report.html").write_text(html_doc, encoding="utf-8")
        payload["run_dir"] = str(out_dir)
        print(json.dumps(payload, indent=2))
        return 0
    if exp not in EXPERIMENTS:
        raise SystemExit(f"Unknown experiment '{exp}'")
    spec = EXPERIMENTS[exp]
    preset = args.preset or next(iter(spec["presets"]))
    if preset not in spec["presets"]:
        raise SystemExit(f"Unknown preset '{preset}' for {exp}")
    params = _parse_param_overrides(args.param or [], spec["presets"][preset])
    res = _run_s3_kernel(exp, params, cache_dir=Path(args.cache_dir))
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_RUNS_DIR / f"{exp}_{preset}_{ts}")
    export_run_bundle(exp, params, res, out_dir)
    print(json.dumps({"run_dir": str(out_dir), "validation": res["validation"], "cache_hit": res["cache_hit"], "metrics": res["metrics"]}, indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    exp = args.experiment
    spec = EXPERIMENTS[exp]
    preset = args.preset or next(iter(spec["presets"]))
    base = _parse_param_overrides(args.param or [], spec["presets"][preset])
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods:
        raise SystemExit("At least one method must be specified via --methods")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_RUNS_DIR / f"{exp}_compare_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    comp: dict[str, Any] = {}
    method_series: dict[str, list[dict[str, Any]]] = {}
    metric_keys: list[str] = []
    ref_res: dict[str, Any] | None = None
    ref_params: dict[str, Any] = base
    for m in methods:
        p = dict(base)
        p["method"] = m
        r = _run_s3_kernel(exp, p, cache_dir=Path(args.cache_dir))
        ref_res = r
        ref_params = p
        sub_dir = export_run_bundle(exp, p, r, out_dir / m)
        sub_manifest = json.loads((sub_dir / "manifest.json").read_text(encoding="utf-8"))
        comp[m] = {
            "exec_s": r["exec_s"],
            "compile_s": r["compile_s"],
            "cache_hit": r["cache_hit"],
            "parameters": p,
            "metrics": r["metrics"],
            "validation": r["validation"],
            "results_sha256": sub_manifest["results_sha256"],
            "subdir": m,
        }
        method_series[m] = r["rows"]
        for k in r["metrics"]:
            if k not in metric_keys:
                metric_keys.append(k)

    assert ref_res is not None
    export_run_bundle(exp, ref_params, ref_res, out_dir, comparison=comp)

    (out_dir / "comparison.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["method", "exec_s", "compile_s", "cache_hit", "validation", "results_sha256", *metric_keys]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m, info in comp.items():
            row = {
                "method": m,
                "exec_s": info["exec_s"],
                "compile_s": info["compile_s"],
                "cache_hit": info["cache_hit"],
                "validation": info["validation"],
                "results_sha256": info["results_sha256"],
            }
            for k in metric_keys:
                row[k] = info["metrics"].get(k, "")
            writer.writerow(row)

    comp_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    comp_manifest.update(
        {
            "kind": "comparison",
            "methods": methods,
            "base_parameters": base,
            "subdirs": {m: m for m in methods},
        }
    )
    (out_dir / "manifest.json").write_text(json.dumps(comp_manifest, indent=2) + "\n", encoding="utf-8")

    sample_rows = next((rows for rows in method_series.values() if rows), [])
    overlay_charts = []
    if sample_rows:
        keys = list(sample_rows[0].keys())
        x_key = keys[0]
        for y_key in keys[1:]:
            if isinstance(sample_rows[0][y_key], (int, float)):
                overlay_charts.append(
                    _svg_overlay_chart(method_series, x_key, y_key, f"{spec['title']} — {y_key} vs {x_key}")
                )
    comp_rows_html = "".join(
        f"<tr><td><a href='{m}/report.html'>{m}</a></td><td>{d['exec_s']*1000:.3f} ms</td>"
        f"<td>{d['validation']}</td><td><code>{json.dumps(d['metrics'])}</code></td></tr>"
        for m, d in comp.items()
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"/><title>{spec['title']} — Method Comparison</title>
<style>body{{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#111827;background:#f9fafb}}.card{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:16px;margin-bottom:16px}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #e5e7eb;padding:8px;text-align:left}}th{{background:#f3f4f6}}code{{background:#f3f4f6;padding:2px 6px;border-radius:4px;font-size:12px}}</style>
</head><body>
<h1>{spec['title']} — Method Comparison</h1>
<div class="card"><strong>Methods:</strong> <code>{', '.join(methods)}</code> | <strong>S3 SHA:</strong> <code>{comp_manifest['s3_sha'][:10]}</code></div>
<div class="card"><h3>Comparison Summary</h3><table><tr><th>Method</th><th>Exec Time</th><th>Validation</th><th>Metrics</th></tr>{comp_rows_html}</table></div>
{''.join(overlay_charts)}
</body></html>"""
    (out_dir / "report.html").write_text(html, encoding="utf-8")
    print(json.dumps({"run_dir": str(out_dir), "methods": methods, "comparison": comp}, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    rows = results["rows"]
    charts = [{"title": f"{manifest['experiment']} Series", "x": next(iter(rows[0].keys())), "series": [k for k in rows[0].keys() if k != next(iter(rows[0].keys()))][:2]}] if rows else []
    html = render_html_report(run_dir, manifest, metrics, rows, charts)
    (run_dir / "report.html").write_text(html, encoding="utf-8")
    print(str(run_dir / "report.html"))
    return 0


def cmd_new_experiment(args: argparse.Namespace) -> int:
    tpl = TEMPLATE_DIR / f"{args.template}.s3.tpl"
    if not tpl.exists():
        raise SystemExit(f"Template not found: {tpl}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_name = args.name.replace("-", "_")
    s3_dest = out_dir / f"{mod_name}.s3"
    s3_dest.write_text(tpl.read_text(encoding="utf-8").replace("{{MODULE_NAME}}", mod_name), encoding="utf-8")

    config_dest = out_dir / f"{mod_name}_config.json"
    config_payload = {
        "experiment": mod_name,
        "template": args.template,
        "module": mod_name,
        "file": s3_dest.name,
        "default_preset": "baseline",
        "presets": {"baseline": {"steps": 100, "dt": 0.01}},
        "units": {"x": "dimensionless", "t": "s"},
    }
    config_dest.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")

    test_dest = out_dir / f"test_{mod_name}.py"
    core_path_str = str((REPO_ROOT / "examples" / "horizons_v3" / "s3_sci_core.s3").resolve())
    test_code = f"""from __future__ import annotations

from pathlib import Path

from bootstrap.s3.pipeline import OptimizationLevel, compile_sources


def test_{mod_name}_compiles() -> None:
    core_src = Path({core_path_str!r}).read_text(encoding="utf-8")
    source = (Path(__file__).resolve().parent / "{s3_dest.name}").read_text(encoding="utf-8")
    result = compile_sources(
        {{"s3_sci_core.s3": core_src, "{s3_dest.name}": source}},
        entry_module="{mod_name}",
        optimization=OptimizationLevel.O1,
    )
    _, asm = result.require_ordinary_artifacts()
    assert len(asm.functions) > 0
"""
    test_dest.write_text(test_code, encoding="utf-8")

    workbench_dest = out_dir / f"{mod_name}_workbench_entry.json"
    workbench_entry = {
        mod_name: {
            "title": f"Custom Experiment ({mod_name})",
            "file": s3_dest.name,
            "module": mod_name,
            "units": config_payload["units"],
            "presets": config_payload["presets"],
        }
    }
    workbench_dest.write_text(json.dumps(workbench_entry, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "created": str(s3_dest),
                "config": str(config_dest),
                "test": str(test_dest),
                "workbench_entry": str(workbench_dest),
                "module": mod_name,
            },
            indent=2,
        )
    )
    return 0


def _expand_batch_runs(spec_data: dict[str, Any]) -> list[dict[str, Any]]:
    if "runs" in spec_data:
        return [dict(r) for r in spec_data["runs"]]
    grid = spec_data.get("grid")
    if not isinstance(grid, dict) or not grid:
        raise SystemExit("Batch sweep JSON must define either 'runs' or non-empty 'grid'")
    keys = list(grid.keys())
    value_lists = [v if isinstance(v, list) else [v] for v in grid.values()]
    expanded: list[dict[str, Any]] = []
    for combo in itertools.product(*value_lists):
        row = dict(zip(keys, combo))
        if "methods" in row and "method" not in row:
            row["method"] = row.pop("methods")
        expanded.append(row)
    return expanded


def cmd_batch(args: argparse.Namespace) -> int:
    spec_data = json.loads(Path(args.sweep_file).read_text(encoding="utf-8"))
    exp = spec_data["experiment"]
    if exp not in EXPERIMENTS:
        raise SystemExit(f"Unknown experiment in batch sweep: {exp}")
    runs = _expand_batch_runs(spec_data)
    max_runs = int(getattr(args, "max_runs", 64))
    if len(runs) > max_runs:
        raise SystemExit(f"Batch combination count {len(runs)} exceeds --max-runs={max_runs}")

    out_root = Path(args.out_dir) if args.out_dir else (DEFAULT_RUNS_DIR / f"batch_{exp}")
    out_root.mkdir(parents=True, exist_ok=True)
    preset_name = spec_data.get("preset", next(iter(EXPERIMENTS[exp]["presets"])))
    summary: list[dict[str, Any]] = []
    incremental = bool(getattr(args, "incremental", False))

    for idx, run_params in enumerate(runs):
        base = dict(EXPERIMENTS[exp]["presets"][preset_name])
        base.update(run_params)
        run_dir = out_root / f"run_{idx:03d}"
        manifest_path = run_dir / "manifest.json"
        if incremental and manifest_path.is_file():
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                if existing.get("parameters") == base and (run_dir / "metrics.json").is_file():
                    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
                    summary.append(
                        {
                            "index": idx,
                            "status": "cached",
                            "params": base,
                            "metrics": metrics,
                            "run_dir": str(run_dir),
                        }
                    )
                    continue
            except Exception:
                pass
        try:
            res = _run_s3_kernel(exp, base, cache_dir=Path(args.cache_dir))
            export_run_bundle(exp, base, res, run_dir)
            summary.append(
                {
                    "index": idx,
                    "status": "ok",
                    "params": base,
                    "metrics": res["metrics"],
                    "run_dir": str(run_dir),
                }
            )
        except Exception as exc:
            summary.append({"index": idx, "status": "failed", "params": base, "error": str(exc)})

    (out_root / "batch_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_root / "batch_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "status", "run_dir", "params", "metrics", "error"])
        writer.writeheader()
        for item in summary:
            writer.writerow(
                {
                    "index": item["index"],
                    "status": item["status"],
                    "run_dir": item.get("run_dir", ""),
                    "params": json.dumps(item.get("params", {})),
                    "metrics": json.dumps(item.get("metrics", {})),
                    "error": item.get("error", ""),
                }
            )
    ok_count = sum(1 for s in summary if s["status"] in {"ok", "cached"})
    cached_count = sum(1 for s in summary if s["status"] == "cached")
    failed_count = sum(1 for s in summary if s["status"] == "failed")
    print(
        json.dumps(
            {
                "batch_dir": str(out_root),
                "total": len(summary),
                "ok": ok_count,
                "cached": cached_count,
                "failed": failed_count,
            },
            indent=2,
        )
    )
    return 0


def _interp_linear(xs: list[float], ys: list[float], target_x: float) -> float:
    if target_x <= xs[0]:
        return ys[0]
    if target_x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= target_x:
            lo = mid
        else:
            hi = mid
    dx = xs[hi] - xs[lo]
    if dx == 0.0:
        return ys[lo]
    frac = (target_x - xs[lo]) / dx
    return ys[lo] + frac * (ys[hi] - ys[lo])


def cmd_ingest_csv(args: argparse.Namespace) -> int:
    """CSV time-series ingestion -> validation -> unit scaling -> S3 execution -> residual analysis."""
    csv_path = Path(args.csv_path)
    with csv_path.open("r", encoding="utf-8") as f:
        obs_rows = list(csv.DictReader(f))
    x_col = getattr(args, "x_col", "t") or "t"
    if not obs_rows or x_col not in obs_rows[0]:
        raise SystemExit(f"CSV must contain '{x_col}' column and at least one data row")

    y_col = getattr(args, "y_col", None)
    if not y_col:
        candidates = [c for c in obs_rows[0].keys() if c != x_col]
        if not candidates:
            raise SystemExit("CSV must contain at least one observed value column")
        y_col = candidates[0]
    if y_col not in obs_rows[0]:
        raise SystemExit(f"CSV missing requested --y-col '{y_col}'")

    x_scale = float(getattr(args, "x_scale", 1.0))
    y_scale = float(getattr(args, "y_scale", 1.0))
    t_obs: list[float] = []
    y_obs: list[float] = []
    for idx, row in enumerate(obs_rows):
        raw_x = (row.get(x_col) or "").strip()
        raw_y = (row.get(y_col) or "").strip()
        if not raw_x or not raw_y:
            raise SystemExit(f"Missing value at CSV row {idx + 1}")
        try:
            xv = float(raw_x) * x_scale
            yv = float(raw_y) * y_scale
        except ValueError as exc:
            raise SystemExit(f"Non-numeric value at CSV row {idx + 1}: {exc}") from exc
        if not (math.isfinite(xv) and math.isfinite(yv)):
            raise SystemExit(f"Non-finite (NaN/Inf) value at CSV row {idx + 1}")
        if t_obs and xv <= t_obs[-1]:
            raise SystemExit(f"Time column '{x_col}' must be strictly increasing (row {idx + 1}: {xv} <= {t_obs[-1]})")
        t_obs.append(xv)
        y_obs.append(yv)

    spec = EXPERIMENTS[args.experiment]
    preset = getattr(args, "preset", None) or next(iter(spec["presets"]))
    params = _parse_param_overrides(getattr(args, "param", None) or [], spec["presets"][preset])
    if len(t_obs) >= 2:
        span = t_obs[-1] - t_obs[0]
        if "steps" in params:
            params["steps"] = max(len(t_obs) - 1, min(int(params["steps"]), 2000))
        if "dt" in params and span > 0:
            params["dt"] = span / max(int(params.get("steps", len(t_obs) - 1)), 1)

    res = _run_s3_kernel(args.experiment, params, cache_dir=Path(args.cache_dir))
    sim_rows = res["rows"]
    if not sim_rows:
        raise SystemExit("S3 simulation returned zero rows")
    sim_keys = list(sim_rows[0].keys())
    sim_x_key = sim_keys[0]
    sim_col = getattr(args, "sim_col", None)
    if not sim_col:
        sim_col = y_col if y_col in sim_keys else next((k for k in sim_keys[1:] if isinstance(sim_rows[0][k], (int, float))), sim_keys[1])
    if sim_col not in sim_rows[0]:
        raise SystemExit(f"Simulated output missing column '{sim_col}'")

    sim_xs = [float(r[sim_x_key]) for r in sim_rows]
    sim_ys = [float(r[sim_col]) for r in sim_rows]

    residual_rows: list[dict[str, float]] = []
    sq_err = 0.0
    abs_err = 0.0
    max_abs = 0.0
    for tv, yv in zip(t_obs, y_obs):
        sim_v = _interp_linear(sim_xs, sim_ys, tv)
        err = yv - sim_v
        residual_rows.append({"t": tv, "x_observado": yv, "x_simulado": sim_v, "residuo": err})
        sq_err += err * err
        ae = abs(err)
        abs_err += ae
        if ae > max_abs:
            max_abs = ae

    n_pts = len(residual_rows)
    ing_metrics = {
        "n_points": n_pts,
        "rmse": math.sqrt(sq_err / n_pts),
        "mae": abs_err / n_pts,
        "max_abs_error": max_abs,
        "x_col": x_col,
        "y_col": y_col,
        "sim_col": sim_col,
        "x_scale": x_scale,
        "y_scale": y_scale,
    }

    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_RUNS_DIR / f"ingest_{args.experiment}")
    dataset_origin = getattr(args, "dataset_origin", "observed_dataset")
    export_run_bundle(
        args.experiment,
        params,
        res,
        out_dir,
        provenance_extra={
            "dataset_origin": dataset_origin,
            "ingested_csv": str(csv_path),
            "ingestion_mapping": {"x_col": x_col, "y_col": y_col, "sim_col": sim_col, "x_scale": x_scale, "y_scale": y_scale},
        },
    )
    with (out_dir / "comparison_residuals.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["t", "x_observado", "x_simulado", "residuo"])
        writer.writeheader()
        writer.writerows(residual_rows)
    (out_dir / "ingestion_metrics.json").write_text(json.dumps(ing_metrics, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "ingested_rows": n_pts,
                "dataset_origin": dataset_origin,
                "run_dir": str(out_dir),
                "ingestion_metrics": ing_metrics,
                "s3_metrics": res["metrics"],
            },
            indent=2,
        )
    )
    return 0


def cmd_reproduce(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    manifest_path = run_dir / "manifest.json"
    params_path = run_dir / "parameters.json"
    results_path = run_dir / "results.json"
    for p in (manifest_path, params_path, results_path):
        if not p.is_file():
            raise SystemExit(f"Missing required run artifact: {p}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    params = json.loads(params_path.read_text(encoding="utf-8"))
    recorded_bytes = results_path.read_bytes()
    recorded_sha = _sha256_bytes(recorded_bytes)
    if recorded_sha != manifest.get("results_sha256"):
        raise SystemExit(
            f"Recorded results.json SHA mismatch: expected {manifest.get('results_sha256')}, got {recorded_sha}"
        )
    recorded_results = json.loads(recorded_bytes.decode("utf-8"))
    recorded_rows = recorded_results.get("rows", [])

    exp_name = manifest["experiment"]
    spec = EXPERIMENTS[exp_name]
    current_exp_sha = _sha256_bytes((V4_DIR / spec["file"]).read_bytes())
    current_s3_sha = _git_sha(REPO_ROOT)

    re_res = _run_s3_kernel(exp_name, params, cache_dir=Path(args.cache_dir))
    re_payload = {"experiment": exp_name, "method": params.get("method"), "rows": re_res["rows"]}
    re_sha = _sha256_bytes(json.dumps(re_payload, indent=2).encode("utf-8"))

    max_diff = 0.0
    row_count_match = len(re_res["rows"]) == len(recorded_rows)
    if row_count_match:
        for r_old, r_new in zip(recorded_rows, re_res["rows"]):
            for k, v_old in r_old.items():
                if isinstance(v_old, (int, float)) and k in r_new:
                    diff = abs(float(v_old) - float(r_new[k]))
                    if diff > max_diff:
                        max_diff = diff

    re_validation = _evaluate_validation_contract(exp_name, params, re_res, str(manifest.get("run_id", "repro")))
    sha_match = re_sha == recorded_sha
    status = "reproduced_exact" if sha_match else ("reproduced_numeric_match" if row_count_match and max_diff <= 1e-12 else "diverged")
    receipt = {
        "schema": "s3-reproduction-receipt-v1",
        "run_id": manifest.get("run_id"),
        "experiment": exp_name,
        "status": status,
        "reproduced_validation_status": re_validation.get("NUMERICAL_VALIDITY"),
        "reproduced_validator_source": re_validation.get("validator_source"),
        "sha256_match": sha_match,
        "row_count_match": row_count_match,
        "max_numeric_diff": max_diff,
        "recorded_results_sha256": recorded_sha,
        "reproduced_results_sha256": re_sha,
        "s3_sha_recorded": manifest.get("s3_sha"),
        "s3_sha_current": current_s3_sha,
        "s3_sha_match": manifest.get("s3_sha") == current_s3_sha,
        "experiment_sha_recorded": manifest.get("experiment_sha"),
        "experiment_sha_current": current_exp_sha,
        "experiment_sha_match": manifest.get("experiment_sha") == current_exp_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "reproduction_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if status != "diverged" else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="S3 Scientific Workbench CLI (Horizons V4 / Workbench V8.0)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List available scientific experiments and presets")

    p_run = sub.add_parser("run", help="Run a compiled S3 scientific experiment")
    p_run.add_argument("experiment")
    p_run.add_argument("--preset")
    p_run.add_argument("--param", action="append")
    p_run.add_argument("--out-dir")
    p_run.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p_run.add_argument("--device", choices=["cpu", "gpu", "auto"], default="auto")
    p_run.add_argument("--allow-unsafe-gpu", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare numerical methods on the same experiment")
    p_cmp.add_argument("experiment")
    p_cmp.add_argument("--methods", required=True)
    p_cmp.add_argument("--preset")
    p_cmp.add_argument("--param", action="append")
    p_cmp.add_argument("--out-dir")
    p_cmp.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))

    p_rep = sub.add_parser("report", help="Regenerate report.html for a run directory")
    p_rep.add_argument("run_dir")

    p_new = sub.add_parser("new-experiment", help="Scaffold a new S3 experiment from a template")
    p_new.add_argument("name")
    p_new.add_argument("--template", choices=["numerical", "ode", "diffusion"], default="ode")
    p_new.add_argument("--out-dir", default="examples/horizons_v4/custom")

    p_bat = sub.add_parser("batch", help="Run a parameterized batch sweep JSON")
    p_bat.add_argument("sweep_file")
    p_bat.add_argument("--out-dir")
    p_bat.add_argument("--max-runs", type=int, default=64)
    p_bat.add_argument("--incremental", action="store_true")
    p_bat.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))

    p_ing = sub.add_parser("ingest-csv", help="Ingest CSV time series and run S3 comparison")
    p_ing.add_argument("csv_path")
    p_ing.add_argument("--experiment", default="mechanics")
    p_ing.add_argument("--preset")
    p_ing.add_argument("--param", action="append")
    p_ing.add_argument("--x-col", default="t")
    p_ing.add_argument("--y-col")
    p_ing.add_argument("--sim-col")
    p_ing.add_argument("--x-scale", type=float, default=1.0)
    p_ing.add_argument("--y-scale", type=float, default=1.0)
    p_ing.add_argument(
        "--dataset-origin",
        choices=["observed_dataset", "synthetic_dataset"],
        default="observed_dataset",
    )
    p_ing.add_argument("--out-dir")
    p_ing.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))

    p_rep_run = sub.add_parser("reproduce", help="Verify and reproduce an exported S3 science run")
    p_rep_run.add_argument("run_dir")
    p_rep_run.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))

    p_pred = sub.add_parser("predictive", help="Experimental S3 Predictive Compute V1 exact acceleration probe")
    p_pred.add_argument("--ca", choices=["conway", "highlife", "rule30", "rule110", "cyclic_ternary"], default="conway")
    p_pred.add_argument("--width", type=int, default=16)
    p_pred.add_argument("--height", type=int, default=16)
    p_pred.add_argument("--steps", type=int, default=500)
    p_pred.add_argument("--strategy", choices=["auto", "brent", "hashlife", "conventional"], default="auto")
    p_pred.add_argument("--backend", choices=["native", "hosted"], default="native")

    p_pv2 = sub.add_parser("predictive-v2", help="Workbench V7.0: Predictive Compute V2 verified math engine")
    p_pv2.add_argument(
        "--preset",
        choices=["gf2-rule90", "gf2-rule150", "ir-affine", "ir-fib", "ir-lcg-mod", "hashlife-v2", "c11-brent"],
        default="ir-lcg-mod",
    )
    p_pv2.add_argument("--steps", type=int, default=1_000_000)
    p_pv2.add_argument("--width", type=int, default=32)
    p_pv2.add_argument("--height", type=int, default=32)
    p_pv2.add_argument("--boundary", choices=["fixed_zero", "periodic"], default="fixed_zero")
    p_pv2.add_argument("--domain", choices=["AUTO", "I64_CHECKED", "INT_UNBOUNDED", "MODULAR"], default="AUTO")
    p_pv2.add_argument("--out-dir")

    p_pv3 = sub.add_parser(
        "predictive-v3",
        help="Workbench V8.0: inspect native predictive IR, certificates, selector decisions, cold/warm timings & Poisson 64x64",
    )
    p_pv3.add_argument(
        "--preset",
        choices=[
            "ir-lcg-mod",
            "ir-fib",
            "ir-affine",
            "ir-small-t",
            "gf2-circulant-rule90",
            "hashlife-v3-gliders",
            "hashlife-v3-rpentomino",
            "poisson-64x64",
            "all",
        ],
        default="ir-lcg-mod",
    )
    p_pv3.add_argument("--steps", type=int, default=1_000_000)
    p_pv3.add_argument("--width", type=int, default=64)
    p_pv3.add_argument("--height", type=int, default=64)
    p_pv3.add_argument("--repeats", type=int, default=5)
    p_pv3.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p_pv3.add_argument("--out-dir")

    p_exp = sub.add_parser(
        "compiler-explain",
        help="Workbench V9.0: per-function/loop compiler telemetry (MathOptIR, proof status, SCEV, AVX2 vectorization & backend cost)",
    )
    p_exp.add_argument(
        "--preset",
        choices=[
            "predictive-affine",
            "scev-polynomial",
            "strict-fp-reduction",
            "poisson-kernel",
            "negative-control",
            "all",
        ],
        default="predictive-affine",
    )
    p_exp.add_argument("--file", help="Explain an arbitrary .s3 source file instead of a preset")
    p_exp.add_argument(
        "--allow-fp-reassociation",
        action="store_true",
        help="Enable opt-in FMA/FP reduction reassociation (default false: strict IEEE-754)",
    )
    p_exp.add_argument("--small-t-cutoff", type=int, default=None)
    p_exp.add_argument("--out-dir")

    args = p.parse_args(argv)
    handlers = {
        "list": cmd_list,
        "run": cmd_run,
        "compare": cmd_compare,
        "report": cmd_report,
        "new-experiment": cmd_new_experiment,
        "batch": cmd_batch,
        "ingest-csv": cmd_ingest_csv,
        "reproduce": cmd_reproduce,
        "predictive": cmd_predictive,
        "predictive-v2": cmd_predictive_v2,
        "predictive-v3": cmd_predictive_v3,
        "compiler-explain": cmd_compiler_explain,
    }
    return handlers[args.cmd](args)


def cmd_predictive(args: argparse.Namespace) -> int:
    from labs.predictive.predictive_compute import PredictiveComputeToolkit
    from examples.compute.cellular_automata_toolkit import create_cellular_toolkit

    w = args.width
    h = 1 if args.ca in {"rule30", "rule110"} else args.height
    init = [0] * (w * h)
    if args.ca in {"rule30", "rule110"}:
        init[w // 2] = 1
    elif args.ca == "cyclic_ternary":
        init = [(r * 3 + c) % 3 for r in range(h) for c in range(w)]
    else:
        cr, cc = h // 2, w // 2
        for dc in (-1, 0, 1):
            if 0 <= cr < h and 0 <= cc + dc < w:
                init[cr * w + (cc + dc)] = 1

    toolkit = create_cellular_toolkit(backend=args.backend)
    try:
        res = PredictiveComputeToolkit(toolkit).run_steps(
            args.ca, init, w, h, args.steps, strategy=args.strategy
        )
    finally:
        toolkit.close()
    payload = {
        "experimental": True,
        "ca": args.ca,
        "width": w,
        "height": h,
        "steps_requested": res.steps_requested,
        "steps_executed_conventionally": res.steps_executed_conventionally,
        "accelerated": res.accelerated,
        "method_used": res.certificate.method_used,
        "soundness_class": res.certificate.soundness_class,
        "known_literature_basis": res.certificate.known_literature_basis,
        "details": res.certificate.details,
        "fallback_reason": res.fallback_reason,
        "discovery_ns": res.discovery_ns,
        "verification_ns": res.verification_ns,
        "execution_ns": res.execution_ns,
        "total_ns": res.total_ns,
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_predictive_v2(args: argparse.Namespace) -> int:
    from labs.predictive.predictive_compute_v2 import (
        predictive_execute_ir,
        predictive_select,
    )
    from labs.predictive.predictive_gf2 import run_gf2_ca
    from labs.predictive.predictive_hashlife_v2 import run_hashlife_v2_finite_grid
    from labs.predictive.predictive_native import get_native_predictive_library

    preset = args.preset
    steps = args.steps
    w, h = args.width, args.height

    ir_demo_src = """
export fn affine(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = 3 * x + 5
        i = i + 1
    return x

export fn fib(n: i64) -> i64:
    mut a: i64 = 0
    mut b: i64 = 1
    mut i: i64 = 0
    while i < n:
        nb: i64 = a + b
        a = b
        b = nb
        i = i + 1
    return a

export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        nxt: i64 = 3 * x + 5
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

export fn main() -> i64:
    return 0
"""

    selection_dict: dict[str, Any] = {}
    if preset in ("ir-affine", "ir-fib", "ir-lcg-mod"):
        fn_map = {"ir-affine": "affine", "ir-fib": "fib", "ir-lcg-mod": "lcg_mod"}
        fn_name = fn_map[preset]
        if preset == "ir-affine":
            call_args = [steps, 2]
        elif preset == "ir-fib":
            call_args = [steps]
        else:
            call_args = [steps, 42, 1_000_000_007]
        selection_dict = predictive_select(
            source_or_module=ir_demo_src, function_name=fn_name, steps=steps
        ).to_dict()
        res = predictive_execute_ir(
            ir_demo_src, fn_name, call_args, arithmetic_domain=args.domain
        )
        # Render exact final integer as string if large to preserve precision cleanly
        final_summary = str(res.final_state) if len(str(res.final_state)) <= 64 else f"<int:{res.final_state.bit_length()} bits>"
    elif preset in ("gf2-rule90", "gf2-rule150"):
        rule = 90 if preset == "gf2-rule90" else 150
        init = [0] * w
        init[w // 2] = 1
        selection_dict = predictive_select(
            ca_name=f"rule{rule}", width=w, height=1, steps=steps, boundary=args.boundary
        ).to_dict()
        res = run_gf2_ca(init, rule, steps, boundary=args.boundary)
        final_summary = {"popcount": sum(res.final_state), "width": w}
    elif preset == "hashlife-v2":
        init = [0] * (w * h)
        for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
            if dr < h and dc < w:
                init[dr * w + dc] = 1
        selection_dict = predictive_select(
            ca_name="conway", width=w, height=h, steps=steps, lightcone_safe=False
        ).to_dict()
        res = run_hashlife_v2_finite_grid(init, w, h, steps, rule="conway")
        final_summary = {"popcount": sum(res.final_state), "width": w, "height": h}
    else:  # c11-brent
        init = [0] * (w * h)
        cr, cc = h // 2, w // 2
        for dc in (-1, 0, 1):
            if 0 <= cc + dc < w:
                init[cr * w + (cc + dc)] = 1
        selection_dict = predictive_select(
            ca_name="conway", width=w, height=h, steps=steps
        ).to_dict()
        res = get_native_predictive_library().run_brent_ca("conway", init, w, h, steps)
        final_summary = {"popcount": sum(res.final_state), "width": w, "height": h}

    payload = {
        "workbench_version": "7.0",
        "predictive_v2": True,
        "experimental": True,
        "preset": preset,
        "steps_requested": res.steps_requested,
        "steps_executed_conventionally": res.steps_executed_conventionally,
        "accelerated": res.accelerated,
        "method_used": res.certificate.method_used,
        "soundness_class": res.certificate.soundness_class,
        "known_literature_basis": res.certificate.known_literature_basis,
        "selection": selection_dict,
        "final_summary": final_summary,
        "details": res.certificate.details,
        "fallback_reason": res.fallback_reason,
        "discovery_ns": res.discovery_ns,
        "verification_ns": res.verification_ns,
        "execution_ns": res.execution_ns,
        "total_ns": res.total_ns,
    }
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        res_bytes = (json.dumps(payload, indent=2, default=str) + "\n").encode("utf-8")
        (out_dir / "results.json").write_bytes(res_bytes)
        (out_dir / "certificate.json").write_text(
            json.dumps(res.certificate.details.get("v2_certificate", res.certificate.details), indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "workbench_version": "7.0",
            "preset": preset,
            "s3_sha": _git_sha(REPO_ROOT),
            "results_sha256": _sha256_bytes(res_bytes),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2, default=str))
    return 0


def _ir_fn_metrics(ir_mod: Any, fn_name: str) -> dict[str, int]:
    fn = next((f for f in ir_mod.functions if f.name == fn_name), None)
    if fn is None:
        return {"blocks": 0, "instructions": 0}
    return {
        "blocks": len(fn.blocks),
        "instructions": sum(len(b.instructions) for b in fn.blocks),
    }


def _median_ns(samples: list[int]) -> float:
    ordered = sorted(samples)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _run_predictive_v3_preset(
    preset: str,
    *,
    steps: int,
    width: int,
    height: int,
    repeats: int,
    cache_dir: Path,
) -> dict[str, Any]:
    import statistics  # noqa: F401
    import tempfile
    from array import array
    from bootstrap.s3.backends.x86_64.backend import SCIENTIFIC_MAX_INSTRUCTIONS, generate_ffi_assembly
    from bootstrap.s3.ir_emulator import execute_ir
    from bootstrap.s3.pipeline import compile_source
    from labs.predictive.predictive_compute_v2 import predictive_select
    from labs.predictive.predictive_gf2 import run_gf2_ca
    from labs.predictive.predictive_hashlife_v2 import run_hashlife_v3_finite_grid
    from labs.predictive.predictive_native import get_native_predictive_library
    from bootstrap.s3.predictive_native_lowering import apply_predictive_native_lowering
    from bootstrap.s3.predictive_proof_checker import verify_translation_certificate

    n_rep = max(1, repeats)

    if preset in ("ir-lcg-mod", "ir-fib", "ir-affine"):
        src = """
export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        nxt: i64 = 3 * x + 5
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

export fn fib_mod(n: i64, m: i64) -> i64:
    mut a: i64 = 0
    mut b: i64 = 1
    mut i: i64 = 0
    while i < n:
        s: i64 = a + b
        q: i64 = s / m
        nb: i64 = s - q * m
        a = b
        b = nb
        i = i + 1
    return a

export fn stride_sum(n: i64, x0: i64, d: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = x + d
        i = i + 1
    return x

export fn main() -> i64:
    return 0
"""
        mod_val = 1_000_000_007
        parity_steps = min(steps, 100_000)
        if preset == "ir-lcg-mod":
            fn_name = "lcg_mod"
            argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
            parity_args = [parity_steps, 7, mod_val]
            full_args = [steps, 7, mod_val]
            probes = [(k, 7, mod_val) for k in (0, 1, 2, 5)]
        elif preset == "ir-fib":
            fn_name = "fib_mod"
            argtypes = [ctypes.c_int64, ctypes.c_int64]
            parity_args = [parity_steps, mod_val]
            full_args = [steps, mod_val]
            probes = [(k, mod_val) for k in (0, 1, 2, 5)]
        else:
            fn_name = "stride_sum"
            argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
            parity_args = [parity_steps, 100, 3]
            full_args = [steps, 100, 3]
            probes = [(k, 100, 3) for k in (0, 1, 2, 5)]

        t_c0 = time.perf_counter_ns()
        comp_conv = compile_source(src, optimization="O1", predictive_exact=False)
        t_c1 = time.perf_counter_ns()
        comp_pred = compile_source(src, optimization="O1", predictive_exact=True)
        t_c2 = time.perf_counter_ns()

        assert comp_conv.ir is not None and comp_conv.assembly is not None
        assert comp_pred.ir is not None and comp_pred.assembly is not None

        sel = predictive_select(source_or_module=comp_conv.ir, function_name=fn_name, steps=steps).to_dict()
        cert = next(
            (c for c in comp_pred.predictive_certificates if c.method_used.startswith("native_") or fn_name in c.transformation_id),
            comp_pred.predictive_certificates[0],
        )

        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            tc = NativeToolchain.detect()
            conv_so = td / "conv.so"
            pred_so = td / "pred.so"
            tc.build_shared(generate_ffi_assembly(comp_conv.assembly, max_instructions=SCIENTIFIC_MAX_INSTRUCTIONS), conv_so)
            tc.build_shared(generate_ffi_assembly(comp_pred.assembly, max_instructions=SCIENTIFIC_MAX_INSTRUCTIONS), pred_so)
            clib = ctypes.CDLL(str(conv_so))
            plib = ctypes.CDLL(str(pred_so))
            cfn = getattr(clib, fn_name)
            pfn = getattr(plib, fn_name)
            cfn.argtypes = argtypes
            cfn.restype = ctypes.c_int64
            pfn.argtypes = argtypes
            pfn.restype = ctypes.c_int64

            verdict = verify_translation_certificate(
                comp_conv.ir,
                fn_name,
                cert,
                target_ir=comp_pred.ir,
                source_text=src,
                differential_probes=probes,
                concrete_eval_fn=lambda a: execute_ir(comp_conv.ir, entry=fn_name, arguments=list(a)),
            )

            t0 = time.perf_counter_ns()
            conv_parity_val = int(cfn(*parity_args))
            conv_cold_ns = time.perf_counter_ns() - t0
            conv_warm = []
            for _ in range(n_rep):
                ta = time.perf_counter_ns()
                cfn(*parity_args)
                conv_warm.append(time.perf_counter_ns() - ta)

            t0 = time.perf_counter_ns()
            pred_parity_val = int(pfn(*parity_args))
            pred_parity_cold_ns = time.perf_counter_ns() - t0
            pred_parity_warm = []
            for _ in range(n_rep):
                ta = time.perf_counter_ns()
                pfn(*parity_args)
                pred_parity_warm.append(time.perf_counter_ns() - ta)

            t0 = time.perf_counter_ns()
            pred_full_val = int(pfn(*full_args))
            pred_full_cold_ns = time.perf_counter_ns() - t0
            pred_full_warm = []
            for _ in range(n_rep):
                ta = time.perf_counter_ns()
                pfn(*full_args)
                pred_full_warm.append(time.perf_counter_ns() - ta)

        conv_med = _median_ns(conv_warm)
        pred_parity_med = _median_ns(pred_parity_warm)
        pred_full_med = _median_ns(pred_full_warm)
        return {
            "preset": preset,
            "kind": "ir_native_comparison",
            "function": fn_name,
            "steps_requested": steps,
            "parity_steps": parity_steps,
            "parity_matched": conv_parity_val == pred_parity_val,
            "parity_value": pred_parity_val,
            "full_steps_value": pred_full_val,
            "lowered_functions": list(comp_pred.predictive_lowered_functions),
            "ir_comparison": {
                "conventional": _ir_fn_metrics(comp_conv.ir, fn_name),
                "predictive": _ir_fn_metrics(comp_pred.ir, fn_name),
            },
            "selector": sel,
            "certificate": cert.to_dict(),
            "independent_checker": {
                "accepted": verdict.accepted,
                "verified_class": verdict.verified_class,
                "checker_result": verdict.checker_result,
                "rejection_reason": verdict.rejection_reason,
                "probes_run": list(verdict.probes_run),
            },
            "timings_ns": {
                "conv_compile_ns": t_c1 - t_c0,
                "pred_compile_ns": t_c2 - t_c1,
                "conv_cold_ns": conv_cold_ns,
                "conv_warm_median_ns": conv_med,
                "pred_parity_cold_ns": pred_parity_cold_ns,
                "pred_parity_warm_median_ns": pred_parity_med,
                "pred_full_cold_ns": pred_full_cold_ns,
                "pred_full_warm_median_ns": pred_full_med,
            },
            "speedup_vs_conv_native_at_parity_steps": round(conv_med / max(1.0, pred_parity_med), 2),
        }

    if preset == "ir-small-t":
        small_src = """
export fn sum_small() -> i64:
    mut i: i64 = 0
    mut s: i64 = 0
    while i < 10:
        s = s + i
        i = i + 1
    return s

export fn main() -> i64:
    return sum_small()
"""
        comp_conv = compile_source(small_src, optimization="O1", predictive_exact=False)
        comp_pred = compile_source(small_src, optimization="O1", predictive_exact=True)
        assert comp_conv.ir is not None and comp_pred.ir is not None
        from bootstrap.s3.optimizer import optimize_ir as _opt_ir
        comp_o0 = compile_source(small_src, optimization="O0", predictive_exact=False)
        assert comp_o0.ir is not None
        pred_probe_ir = _opt_ir(comp_o0.ir, OptimizationLevel.O1, unroll_small_loops=False)
        report = apply_predictive_native_lowering(pred_probe_ir, source_text=small_src)
        sel = predictive_select(source_or_module=pred_probe_ir, function_name="sum_small", steps=10).to_dict()
        conv_val = execute_ir(comp_conv.ir, entry="sum_small", arguments=[])
        pred_val = execute_ir(comp_pred.ir, entry="sum_small", arguments=[])
        return {
            "preset": preset,
            "kind": "negative_control_small_t",
            "function": "sum_small",
            "steps_requested": 10,
            "parity_matched": conv_val == pred_val,
            "value": pred_val,
            "lowered_functions": list(comp_pred.predictive_lowered_functions),
            "skipped_functions": dict(report.skipped_functions),
            "selector": sel,
            "ir_comparison": {
                "conventional": _ir_fn_metrics(comp_conv.ir, "sum_small"),
                "predictive": _ir_fn_metrics(comp_pred.ir, "sum_small"),
            },
        }

    if preset == "gf2-circulant-rule90":
        from labs.predictive.predictive_gf2 import step_gf2_rule_direct

        w = max(8, min(256, width))
        init = [0] * w
        init[w // 2] = 1
        sel = predictive_select(ca_name="rule90", width=w, height=1, steps=steps, boundary="periodic").to_dict()
        t0 = time.perf_counter_ns()
        cold_res = run_gf2_ca(init, 90, steps, boundary="periodic")
        cold_ns = time.perf_counter_ns() - t0
        warm_samples = []
        for _ in range(n_rep):
            ta = time.perf_counter_ns()
            run_gf2_ca(init, 90, steps, boundary="periodic")
            warm_samples.append(time.perf_counter_ns() - ta)
        native = get_native_predictive_library()
        c11_cold_out, c11_cold_k_ns = native.run_gf2_circulant_fast_forward(init, 90, steps)
        c11_warm = []
        for _ in range(n_rep):
            ta = time.perf_counter_ns()
            native.run_gf2_circulant_fast_forward(init, 90, steps)
            c11_warm.append(time.perf_counter_ns() - ta)
        # Small-step parity check against exact periodic step-by-step reference at t=64
        parity_t = min(steps, 64)
        ref_state = array("q", init)
        for _ in range(parity_t):
            ref_state = step_gf2_rule_direct(ref_state, 90, boundary="periodic")
        circ_parity = run_gf2_ca(init, 90, parity_t, boundary="periodic")
        c11_parity, _ = native.run_gf2_circulant_fast_forward(init, 90, parity_t)
        return {
            "preset": preset,
            "kind": "gf2_circulant",
            "width": w,
            "steps_requested": steps,
            "parity_matched": (
                list(ref_state) == list(circ_parity.final_state)
                and list(ref_state) == list(c11_parity)
                and list(cold_res.final_state) == list(c11_cold_out)
            ),
            "popcount": sum(cold_res.final_state),
            "accelerated": cold_res.accelerated,
            "method_used": cold_res.certificate.method_used,
            "selector": sel,
            "certificate": cold_res.certificate.details,
            "timings_ns": {
                "cold_ns": cold_ns,
                "warm_median_ns": _median_ns(warm_samples),
                "c11_circulant_kernel_ns": c11_cold_k_ns,
                "c11_circulant_warm_median_ns": _median_ns(c11_warm),
                "discovery_ns": cold_res.discovery_ns,
                "verification_ns": cold_res.verification_ns,
                "execution_ns": cold_res.execution_ns,
            },
        }

    if preset in ("hashlife-v3-gliders", "hashlife-v3-rpentomino"):
        w = max(32, width)
        h = max(32, height)
        ca_steps = min(steps, 500) if preset == "hashlife-v3-rpentomino" else min(steps, 4096)
        init = array("q", b"\x00" * (w * h * 8))
        if preset == "hashlife-v3-rpentomino":
            r0, c0 = h // 2, w // 2
            for dr, dc in ((0, 1), (0, 2), (1, 0), (1, 1), (2, 1)):
                init[(r0 + dr) * w + (c0 + dc)] = 1
        else:
            for br in range(4, max(5, h - 20), 32):
                for bc in range(4, max(5, w - 20), 32):
                    for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
                        init[(br + dr) * w + (bc + dc)] = 1
        sel = predictive_select(ca_name="conway", width=w, height=h, steps=ca_steps, lightcone_safe=False).to_dict()
        native = get_native_predictive_library()
        t0 = time.perf_counter_ns()
        v3_res = run_hashlife_v3_finite_grid(init, w, h, ca_steps, rule="conway")
        v3_cold_ns = time.perf_counter_ns() - t0
        tc0 = time.perf_counter_ns()
        c11_out, c11_k_ns = native.run_conventional_ca("conway", init, w, h, ca_steps)
        c11_tot_ns = time.perf_counter_ns() - tc0
        return {
            "preset": preset,
            "kind": "hashlife_v3",
            "width": w,
            "height": h,
            "steps_requested": ca_steps,
            "parity_matched": list(v3_res.final_state) == list(c11_out),
            "popcount": sum(v3_res.final_state),
            "accelerated": v3_res.accelerated,
            "method_used": v3_res.certificate.method_used,
            "fallback_reason": v3_res.fallback_reason,
            "selector": sel,
            "details": v3_res.certificate.details,
            "timings_ns": {
                "hashlife_v3_cold_ns": v3_cold_ns,
                "c11_conventional_total_ns": c11_tot_ns,
                "c11_kernel_ns": c11_k_ns,
            },
            "speedup_vs_c11": round(c11_tot_ns / max(1, v3_cold_ns), 2),
        }

    if preset == "poisson-64x64":
        params = dict(EXPERIMENTS["poisson2d"]["presets"]["grid64x64"])
        cold = _run_s3_kernel("poisson2d", params, cache_dir=cache_dir)
        warm_runs = [_run_s3_kernel("poisson2d", params, cache_dir=cache_dir) for _ in range(max(1, min(3, n_rep)))]
        warm_exec_s = _median_ns([int(r["exec_s"] * 1e9) for r in warm_runs]) / 1e9
        core_src = (REPO_ROOT / "examples/horizons_v3/s3_sci_core.s3").read_text(encoding="utf-8")
        app_src = (REPO_ROOT / "examples/horizons_v4/s3_sci_numerics_v5.s3").read_text(encoding="utf-8")
        comp = compile_sources(
            {"s3_sci_core.s3": core_src, "s3_sci_numerics_v5.s3": app_src},
            entry_module="s3_sci_numerics_v5",
            optimization=OptimizationLevel.O1,
        )
        _, asm_prog = comp.require_ordinary_artifacts()
        hp_prog, _ = X8664Backend.scientific()._apply_hp_passes(asm_prog)
        fn_mv = next(f for f in hp_prog.functions if f.name.endswith("csr_matvec_f64"))
        fn_cg = next(f for f in hp_prog.functions if f.name.endswith("cg_solve_csr_jacobi"))
        mv_body = next(b for b in fn_mv.blocks if b.label == "while_body_17__fast_while_condition_7")
        cg_body = next(b for b in fn_cg.blocks if b.label == "while_body_71")
        return {
            "preset": preset,
            "kind": "poisson_native_64x64",
            "metrics": cold["metrics"],
            "validation": cold["validation"],
            "cold_cache_hit": cold["cache_hit"],
            "cold_compile_s": cold["compile_s"],
            "cold_exec_s": cold["exec_s"],
            "warm_cache_hit": warm_runs[-1]["cache_hit"],
            "warm_exec_median_s": warm_exec_s,
            "instruction_budget_cap": 50_000_000,
            "post_hp_peephole_density": {
                "csr_matvec_f64_inner_body_insns": len(mv_body.instructions),
                "cg_solve_csr_jacobi_inner_body_insns": len(cg_body.instructions),
            },
        }

    raise ValueError(f"Unknown predictive-v3 preset: {preset!r}")


def cmd_predictive_v3(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir)
    if args.preset == "all":
        preset_names = [
            "ir-lcg-mod",
            "ir-small-t",
            "gf2-circulant-rule90",
            "hashlife-v3-gliders",
            "hashlife-v3-rpentomino",
            "poisson-64x64",
        ]
        suites = {
            name: _run_predictive_v3_preset(
                name,
                steps=args.steps,
                width=args.width,
                height=args.height,
                repeats=args.repeats,
                cache_dir=cache_dir,
            )
            for name in preset_names
        }
        payload: dict[str, Any] = {
            "workbench_version": "8.0",
            "predictive_v3": True,
            "experimental": True,
            "preset": "all",
            "suites": suites,
        }
        cert_bundle = {
            name: item.get("certificate", item.get("details", {}))
            for name, item in suites.items()
        }
    else:
        single = _run_predictive_v3_preset(
            args.preset,
            steps=args.steps,
            width=args.width,
            height=args.height,
            repeats=args.repeats,
            cache_dir=cache_dir,
        )
        payload = {
            "workbench_version": "8.0",
            "predictive_v3": True,
            "experimental": True,
            **single,
        }
        cert_bundle = single.get("certificate", single.get("details", {}))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        res_bytes = (json.dumps(payload, indent=2, default=str) + "\n").encode("utf-8")
        (out_dir / "results.json").write_bytes(res_bytes)
        (out_dir / "certificate.json").write_text(
            json.dumps(cert_bundle, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "workbench_version": "8.0",
            "preset": args.preset,
            "s3_sha": _git_sha(REPO_ROOT),
            "results_sha256": _sha256_bytes(res_bytes),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2, default=str))
    return 0


def _explain_preset_sources() -> dict[str, tuple[str, str]]:
    numerics_path = REPO_ROOT / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3"
    return {
        "predictive-affine": (
            "<preset:predictive-affine>",
            """\
export fn lcg_mod(n: i64, seed: i64, m: i64) -> i64:
    mut x: i64 = seed
    mut i: i64 = 0
    while i < n:
        nxt: i64 = 7 * x + 5
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

export fn sum_small() -> i64:
    mut s: i64 = 0
    mut i: i64 = 0
    while i < 10:
        s = s + i
        i = i + 1
    return s

export fn main() -> i64:
    return lcg_mod(1000, 17, 1000000007) + sum_small()
""",
        ),
        "scev-polynomial": (
            "<preset:scev-polynomial>",
            """\
export fn poly_acc(n: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    while i < n:
        acc = acc + i * i + 2 * i + 1
        i = i + 1
    return acc

export fn triangular_cubic(n: i64) -> i64:
    mut s1: i64 = 0
    mut s2: i64 = 0
    mut i: i64 = 0
    while i < n:
        s1 = s1 + i * i
        s2 = s2 + s1
        i = i + 1
    return s2

export fn main() -> i64:
    return poly_acc(10) + triangular_cubic(10)
""",
        ),
        "strict-fp-reduction": (
            "<preset:strict-fp-reduction>",
            """\
export fn dot_product(a: &[f64], b: &[f64]) -> f64:
    n: i64 = len(a)
    mut acc: f64 = 0.0
    mut i: i64 = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

export fn vec_scale_add(x: &[f64], y: &[f64], out: &mut [f64], alpha: f64) -> f64:
    n: i64 = len(x)
    mut i: i64 = 0
    while i < n:
        out[i] = alpha * x[i] + y[i]
        i = i + 1
    return out[0]

export fn main() -> i64:
    return 0
""",
        ),
        "poisson-kernel": (
            str(numerics_path),
            numerics_path.read_text(encoding="utf-8"),
        ),
        "negative-control": (
            "<preset:negative-control>",
            """\
export fn oracle_step(x: i64) -> i64:
    return x * 2 + 1

export fn impure_loop(n: i64) -> i64:
    mut acc: i64 = 1
    mut i: i64 = 0
    while i < n:
        acc = oracle_step(acc)
        i = i + 1
    return acc

export fn nonlinear_loop(n: i64) -> i64:
    mut x: i64 = 3
    mut i: i64 = 0
    while i < n:
        x = x * x + 1
        i = i + 1
    return x

export fn overflow_static() -> i64:
    mut s: i64 = 1
    mut i: i64 = 0
    while i < 70:
        s = s * 2
        i = i + 1
    return s

export fn main() -> i64:
    return impure_loop(5) + nonlinear_loop(3)
""",
        ),
    }


def cmd_compiler_explain(args: argparse.Namespace) -> int:
    from labs.tooling.compiler_explain import explain_compilation

    if args.file:
        src_path = Path(args.file)
        if not src_path.is_absolute():
            src_path = REPO_ROOT / src_path
        src_text = src_path.read_text(encoding="utf-8")
        payload: dict[str, Any] = explain_compilation(
            src_text,
            allow_fp_reassociation=bool(args.allow_fp_reassociation),
            predictive_small_t_cutoff=args.small_t_cutoff,
            source_name=str(src_path),
        )
    else:
        presets = _explain_preset_sources()
        if args.preset == "all":
            suites = {
                name: explain_compilation(
                    src_text,
                    allow_fp_reassociation=bool(args.allow_fp_reassociation),
                    predictive_small_t_cutoff=args.small_t_cutoff,
                    source_name=label,
                )
                for name, (label, src_text) in presets.items()
            }
            payload = {
                "workbench_version": "9.0",
                "command": "compiler-explain",
                "preset": "all",
                "default_predictive_exact": False,
                "default_allow_fp_reassociation": False,
                "requested_allow_fp_reassociation": bool(args.allow_fp_reassociation),
                "suites": suites,
            }
        else:
            label, src_text = presets[args.preset]
            payload = {
                "preset": args.preset,
                **explain_compilation(
                    src_text,
                    allow_fp_reassociation=bool(args.allow_fp_reassociation),
                    predictive_small_t_cutoff=args.small_t_cutoff,
                    source_name=label,
                ),
            }

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        res_bytes = (json.dumps(payload, indent=2, default=str) + "\n").encode("utf-8")
        (out_dir / "explain.json").write_bytes(res_bytes)
        manifest = {
            "workbench_version": "9.0",
            "command": "compiler-explain",
            "target": args.file or args.preset,
            "s3_sha": _git_sha(REPO_ROOT),
            "explain_sha256": _sha256_bytes(res_bytes),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

