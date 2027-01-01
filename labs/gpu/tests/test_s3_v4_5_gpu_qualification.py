from __future__ import annotations

import logging

from labs.gpu.runtime import (
    GpuDeviceInfo,
    execute_with_cpu_fallback,
    qualify_gpu_workload,
)


def _rx580_device() -> GpuDeviceInfo:
    return GpuDeviceInfo(
        name="AMD Radeon RX 580 2048SP",
        vendor="AMD",
        driver="AMD proprietary",
        backend="Vulkan",
        adapter_type="DiscreteGPU",
        is_physical=True,
        max_buffer_size=268435456,
        max_compute_workgroup_size_x=256,
        max_compute_workgroup_size_y=256,
        max_compute_invocations_per_workgroup=256,
        max_compute_workgroups_per_dimension=65535,
    )


def test_gpu_qualification_contract_flags() -> None:
    rx580 = _rx580_device()

    # No device
    no_dev = qualify_gpu_workload(device_info=None, op_kind="axpy", num_elements=4096)
    d = no_dev.to_dict()
    assert set(d.keys()) >= {
        "GPU_DEVICE_AVAILABLE",
        "GPU_DEVICE_QUALIFIED",
        "GPU_WORKLOAD_QUALIFIED",
        "GPU_BUFFER_INTEGRITY",
        "GPU_RESULT_VALIDATED",
        "GPU_FALLBACK_AVAILABLE",
    }
    assert d["GPU_DEVICE_AVAILABLE"] is False
    assert d["GPU_WORKLOAD_QUALIFIED"] is False

    # MatMul on RX 580 is disqualified
    mm = qualify_gpu_workload(device_info=rx580, op_kind="matmul", num_elements=4096)
    assert mm.gpu_device_available is True
    assert mm.gpu_device_qualified is True
    assert mm.gpu_workload_qualified is False
    assert "rx580" in mm.reason

    # Multi-step wave2d within conservative bounds is qualified
    w2d = qualify_gpu_workload(device_info=rx580, op_kind="wave2d", num_elements=4096, steps=16)
    assert w2d.gpu_device_available is True
    assert w2d.gpu_device_qualified is True
    assert w2d.gpu_workload_qualified is True

    # Prior failure disqualifies device & workload
    failed = qualify_gpu_workload(device_info=rx580, op_kind="wave2d", num_elements=4096, steps=16, failure_count=1)
    assert failed.gpu_device_qualified is False
    assert failed.gpu_workload_qualified is False


def test_execute_with_cpu_fallback_logs_and_preserves_semantics(caplog) -> None:
    rx580 = _rx580_device()
    with caplog.at_level(logging.WARNING, logger="s3.gpu.runtime"):
        # Unqualified matmul routes to CPU without calling gpu_fn
        res_mm = execute_with_cpu_fallback(
            device_info=rx580,
            op_kind="matmul",
            num_elements=4096,
            gpu_fn=lambda: (_ for _ in ()).throw(AssertionError("should not run GPU")),
            cpu_fallback_fn=lambda: [1.0, 2.0, 3.0, 4.0],
        )
        assert res_mm.actual_backend == "cpu"
        assert res_mm.fallback_used is True
        assert res_mm.value == [1.0, 2.0, 3.0, 4.0]
        assert any("routed to CPU fallback" in rec.message for rec in caplog.records)

        # Qualified wave2d whose validation fails falls back safely to CPU
        res_bad = execute_with_cpu_fallback(
            device_info=rx580,
            op_kind="wave2d",
            num_elements=4096,
            steps=16,
            gpu_fn=lambda: [float("nan")],
            cpu_fallback_fn=lambda: [0.5, 0.25],
            validate_fn=lambda out: all(abs(x) < 10.0 for x in out),
        )
        assert res_bad.actual_backend == "cpu"
        assert res_bad.fallback_used is True
        assert res_bad.contract.gpu_buffer_integrity is False
        assert res_bad.value == [0.5, 0.25]

        # Qualified & validated GPU execution succeeds
        res_ok = execute_with_cpu_fallback(
            device_info=rx580,
            op_kind="wave2d",
            num_elements=4096,
            steps=16,
            gpu_fn=lambda: [0.5, 0.25],
            cpu_fallback_fn=lambda: [0.0, 0.0],
            validate_fn=lambda out: out == [0.5, 0.25],
        )
        assert res_ok.actual_backend == "gpu"
        assert res_ok.fallback_used is False
        assert res_ok.contract.gpu_result_validated is True
        assert res_ok.value == [0.5, 0.25]

