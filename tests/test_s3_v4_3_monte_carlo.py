from __future__ import annotations

import ctypes
import math
from pathlib import Path

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def test_monte_carlo_v1_convergence_and_reproducibility(tmp_path: Path) -> None:
    tc = NativeToolchain.detect()
    if tc is None:
        return
    src = (Path(__file__).resolve().parents[1] / "examples" / "horizons_v4" / "s3_monte_carlo_v1.s3").read_text(
        encoding="utf-8"
    )
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    asm = X8664Backend(register_allocation=True, selective_hp_cost_model=True)._generate_ffi(ap)
    so = tc.build_shared(asm, tmp_path / "s3_mc_v1.so")
    lib = ctypes.CDLL(str(so))

    lib.mc_estimate_pi.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.mc_estimate_pi.restype = ctypes.c_double
    lib.mc_estimate_integral_x2.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.mc_estimate_integral_x2.restype = ctypes.c_double

    # Seed reproducibility
    pi_a = lib.mc_estimate_pi(1000, 42)
    pi_b = lib.mc_estimate_pi(1000, 42)
    assert pi_a == pi_b
    assert abs(pi_a - math.pi) < 0.2

    # 1/sqrt(N) error convergence on integral of x^2 over [0, 1] = 1/3
    e_small = abs(lib.mc_estimate_integral_x2(200, 1337) - (1.0 / 3.0))
    e_large = abs(lib.mc_estimate_integral_x2(2000, 1337) - (1.0 / 3.0))
    assert e_large < 0.02
    assert e_large < e_small or e_small < 0.05

