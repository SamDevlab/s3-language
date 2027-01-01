"""V12: cost-aware GPU recommendation, exact workload and hard safety gates."""
from dataclasses import replace
import pytest

from labs.gpu.runtime import GpuDeviceInfo
from labs.gpu.empirical_dispatch import (
    GpuEmpiricalCalibration,GpuCalibrationError,
    choose_empirical_gpu_route,
)

HASH="a"*64
HOST="testhost-rx580-vulkan-pinned"

def rx580():
    return GpuDeviceInfo(
        name="AMD Radeon RX 580 2048SP",vendor="AMD",driver="26.1.1",
        backend="Vulkan",adapter_type="DiscreteGPU",is_physical=True,
        max_buffer_size=268435456,max_compute_workgroup_size_x=256,
        max_compute_workgroup_size_y=256,max_compute_invocations_per_workgroup=256,
        max_compute_workgroups_per_dimension=65535,
    )


def evidence(width,cpu_ms,gpu_ms):
    return GpuEmpiricalCalibration(
        s3_kernel_sha256=HASH,host_fingerprint=HOST,device_name=rx580().name,
        workload_kind="conway",width=width,height=width,steps=50,
        element_bytes=4,num_buffers=2,precision="i32_exact",
        resident_between_steps=True,
        cpu_total_ms_samples=tuple(cpu_ms*(1+.01*(i-3)) for i in range(7)),
        gpu_total_ms_samples=tuple(gpu_ms*(1+.01*(i-3)) for i in range(7)),
        s3_gpu_result_parity=True,physical_gpu_used=True,readback_verified=True,
    )


def select(width,measurement=None,**overrides):
    kw=dict(device=rx580(),host_fingerprint=HOST,s3_kernel_sha256=HASH,
            workload_kind="conway",width=width,height=width,steps=50,
            precision="i32_exact",resident_between_steps=True,evidence=measurement)
    kw.update(overrides)
    return choose_empirical_gpu_route(**kw)


def test_measured_small_cpu_large_gpu_both_fall_back_to_cpu_if_no_calibration():
    c=select(64,evidence(64,3.45,8.95))
    assert c.target=="cpu"
    assert "NOT_ENOUGH_FASTER" in c.reason
    g=select(128,evidence(128,12.49,7.69))
    assert g.target=="gpu"
    assert g.measured_ratio<1
    assert g.automatic_production_dispatch_enabled is False
    assert select(128).target=="cpu"


def test_uncertainty_source_host_shape_precision_and_residency_never_extrapolate():
    good=evidence(128,12.49,7.69)
    for ex in (
        replace(good,host_fingerprint="wrong"),
        replace(good,width=64),
        replace(good,s3_kernel_sha256="b"*64),
        replace(good,precision="f32_tolerance"),
        replace(good,resident_between_steps=False),
    ):
        assert select(128,ex).target=="cpu"
        assert select(128,ex).reason=="CALIBRATION_SCOPE_MISMATCH"
    assert select(128,good,steps=51).target=="cpu"
    assert select(128,good,precision="f64_strict").target=="cpu"


def test_hard_device_failure_and_disqualified_op_beat_empirical_perf():
    good=evidence(128,12.49,7.69)
    bad=select(128,good,failure_count=1)
    assert bad.target=="cpu" and "HARD_GPU" in bad.reason
    bad=select(128,good,workload_kind="matmul")
    assert bad.target=="cpu"
    assert "matmul" in bad.contract.reason


def test_corrupt_incomplete_or_unpaired_evidence_rejected():
    good=evidence(128,12.49,7.69)
    for ex in (
        replace(good,s3_gpu_result_parity=False),
        replace(good,physical_gpu_used=False),
        replace(good,readback_verified=False),
        replace(good,cpu_total_ms_samples=(10.,)),
        replace(good,gpu_total_ms_samples=(7.,)*5),
        replace(good,gpu_total_ms_samples=(float("nan"),)*7),
    ):
        assert select(128,ex).target=="cpu"
    with pytest.raises(GpuCalibrationError):
        select(0,good)
    for kw in ({"steps":True},{"s3_kernel_sha256":"fake"},{"required_speedup":float("nan")}):
        with pytest.raises(GpuCalibrationError):
            select(128,good,**kw)
