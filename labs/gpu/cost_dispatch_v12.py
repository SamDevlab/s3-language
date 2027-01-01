"""S3 V12 fail-closed CPU/GPU placement *planning* experiment.

This module does not dispatch a kernel. Actual GPU execution remains behind
existing WGSL eligibility and runtime checks. Recommendations require
multiple independent physical-GPU calibration sessions, full parity, exact
workload/precision matches and an independent native CPU comparator.
Historic one-session NumPy comparisons deliberately cannot qualify GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from labs.gpu.eligibility import GpuEligibilityReport

BackendChoice = Literal["CPU", "GPU"]


@dataclass(frozen=True, slots=True)
class WorkloadFootprint:
    kernel_hash: str
    device_id: str
    width: int
    height: int
    iterations: int
    upload_bytes: int
    readback_bytes: int
    resident: bool
    precision_contract: str


@dataclass(frozen=True, slots=True)
class PhysicalCalibration:
    footprint: WorkloadFootprint
    session_id: str
    round_count: int
    physical_gpu: bool
    parity_passed: bool
    cpu_comparator: Literal["native_s3", "native_c", "numpy"]
    cpu_total_ms: float
    gpu_total_ms: float


@dataclass(frozen=True, slots=True)
class PlacementDecision:
    selected: BackendChoice
    reason: str
    accepted_sessions: int
    worst_gpu_ms: float | None = None
    best_cpu_ms: float | None = None
    automatic_production_dispatch: bool = False


def qualify_device_placement(
    eligibility: GpuEligibilityReport,
    footprint: WorkloadFootprint,
    calibrations: tuple[PhysicalCalibration, ...],
    *,
    enable_experimental: bool = False,
    minimum_independent_sessions: int = 3,
    required_speedup: float = 1.25,
) -> PlacementDecision:
    def cpu(reason: str, n: int = 0) -> PlacementDecision:
        return PlacementDecision("CPU", reason, n)

    if not enable_experimental:
        return cpu("EXPERIMENTAL_OPT_IN_REQUIRED")
    if not eligibility.eligible:
        return cpu("GPU_ELIGIBILITY_REJECTED")
    if eligibility.narrowing_contract != footprint.precision_contract:
        return cpu("PRECISION_CONTRACT_MISMATCH")
    if (not footprint.kernel_hash or not footprint.device_id or
            min(footprint.width, footprint.height, footprint.iterations) <= 0 or
            min(footprint.upload_bytes, footprint.readback_bytes) < 0):
        return cpu("INVALID_FOOTPRINT")
    if (type(minimum_independent_sessions) is not int or
            minimum_independent_sessions < 3 or
            not (1.05 <= required_speedup <= 4.0)):
        return cpu("UNSAFE_SELECTION_POLICY")

    good: list[PhysicalCalibration] = []
    for point in calibrations:
        if (point.footprint != footprint or not point.physical_gpu or
                not point.parity_passed or point.round_count < 7 or
                point.cpu_comparator not in ("native_c", "native_s3") or
                not point.session_id or not (point.cpu_total_ms > 0) or
                not (point.gpu_total_ms > 0) or
                not (point.cpu_total_ms < float("inf")) or
                not (point.gpu_total_ms < float("inf"))):
            continue
        good.append(point)
    if len({p.session_id for p in good}) < minimum_independent_sessions:
        return cpu("INSUFFICIENT_INDEPENDENT_NATIVE_CALIBRATION",
                   len({p.session_id for p in good}))

    # Exactly one entry per independent session for conservative qualification.
    if len(good) != len({p.session_id for p in good}):
        return cpu("DUPLICATE_CALIBRATION_SESSIONS")
    comparators = {p.cpu_comparator for p in good}
    if len(comparators) != 1:
        return cpu("MIXED_CPU_REFERENCE_CLASS")
    worst_gpu = max(p.gpu_total_ms for p in good)
    best_cpu = min(p.cpu_total_ms for p in good)
    if worst_gpu * required_speedup >= best_cpu:
        return PlacementDecision(
            "CPU", "NO_CONSERVATIVE_GPU_GAIN", len(good), worst_gpu, best_cpu
        )
    return PlacementDecision(
        "GPU", "REPEATED_PHYSICAL_PARITY_WITH_NATIVE_CPU_GAIN",
        len(good), worst_gpu, best_cpu,
        automatic_production_dispatch=False,
    )
