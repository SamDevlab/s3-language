"""V12 device-placement planner: never fabricate physical measurements."""
from __future__ import annotations

from dataclasses import replace

from labs.gpu.eligibility import GpuEligibilityReport
from labs.gpu.cost_dispatch_v12 import (
    WorkloadFootprint, PhysicalCalibration, qualify_device_placement,
)

CONTRACT = "explicit_f64_to_f32_and_i64_to_i32_tol_1e-5"


def eligible() -> GpuEligibilityReport:
    return GpuEligibilityReport(
        eligible=True, function_name="conway_gpu", reason="eligible",
        narrowing_contract=CONTRACT, slice_params=(), scalar_params=(),
    )


def work() -> WorkloadFootprint:
    return WorkloadFootprint(
        "hash_of_actual_kernel", "AMD_RX580_SESSION", 128, 128, 50,
        65536, 65536, True, CONTRACT,
    )


def points(*, comparator="native_c", gpu=7.6, cpu=12.5, sessions=3):
    fp = work()
    return tuple(PhysicalCalibration(
        fp, f"session-{i}", 7, True, True, comparator, cpu, gpu
    ) for i in range(sessions))


def test_historical_single_session_numpy_baseline_never_authorizes_gpu():
    hist = points(comparator="numpy", sessions=1)
    result = qualify_device_placement(
        eligible(), work(), hist, enable_experimental=True,
    )
    assert result.selected == "CPU"
    assert result.reason == "INSUFFICIENT_INDEPENDENT_NATIVE_CALIBRATION"


def test_eligible_three_session_native_gain_is_experimental_only():
    result = qualify_device_placement(
        eligible(), work(), points(), enable_experimental=True,
    )
    assert result.selected == "GPU"
    assert result.accepted_sessions == 3
    assert result.automatic_production_dispatch is False
    assert result.worst_gpu_ms == 7.6


def test_exact_footprint_and_precision_mismatch_fail_closed():
    fp = work()
    altered = replace(fp, iterations=51)
    assert qualify_device_placement(
        eligible(), altered, points(), enable_experimental=True,
    ).selected == "CPU"
    altered = replace(fp, precision_contract="exact_32bit")
    assert qualify_device_placement(
        eligible(), altered, points(), enable_experimental=True,
    ).reason == "PRECISION_CONTRACT_MISMATCH"


def test_native_reference_gain_must_be_conservative():
    result = qualify_device_placement(
        eligible(), work(), points(gpu=9.9, cpu=12), enable_experimental=True,
    )
    assert result.selected == "CPU"
    assert result.reason == "NO_CONSERVATIVE_GPU_GAIN"


def test_reject_mixed_or_duplicate_sessions():
    rows = points()
    mixed = rows[:2] + (replace(rows[2], cpu_comparator="native_s3"),)
    assert qualify_device_placement(
        eligible(), work(), mixed, enable_experimental=True
    ).reason == "MIXED_CPU_REFERENCE_CLASS"
    dup = rows[:2] + (replace(rows[2], session_id="session-1"),)
    assert qualify_device_placement(
        eligible(), work(), dup, enable_experimental=True
    ).selected == "CPU"


def test_not_eligible_or_not_opted_in_never_uses_gpu():
    assert qualify_device_placement(eligible(), work(), points()).selected == "CPU"
    ineligible = replace(eligible(), eligible=False)
    assert qualify_device_placement(
        ineligible, work(), points(), enable_experimental=True
    ).reason == "GPU_ELIGIBILITY_REJECTED"


def test_reject_calibration_with_wrong_hardware_or_unproven_parity():
    rows = points()
    invalid = (replace(rows[0], physical_gpu=False),
               replace(rows[1], parity_passed=False), rows[2])
    assert qualify_device_placement(
        eligible(), work(), invalid, enable_experimental=True
    ).reason == "INSUFFICIENT_INDEPENDENT_NATIVE_CALIBRATION"
