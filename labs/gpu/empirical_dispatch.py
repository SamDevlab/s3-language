"""V12 opt-in, evidence-bounded CPU vs physical-GPU dispatch planner.

Calibration is EXACT-WORKLOAD only: same device, host, source/shape, precision,
residency and step count. The existing GPU qualification contract remains the
hard authority; measured speedup NEVER overrides unsafe/failing devices.
No GPU dispatch occurs here, and no production runtime default changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import median

from labs.gpu.runtime import (
    GpuDeviceInfo,GpuQualificationContract,qualify_gpu_workload,
)


class GpuCalibrationError(ValueError):
    pass


@dataclass(frozen=True)
class GpuEmpiricalCalibration:
    s3_kernel_sha256: str
    host_fingerprint: str
    device_name: str
    workload_kind: str
    width: int
    height: int
    steps: int
    element_bytes: int
    num_buffers: int
    precision: str
    resident_between_steps: bool
    cpu_total_ms_samples: tuple[float,...]
    gpu_total_ms_samples: tuple[float,...]
    s3_gpu_result_parity: bool
    physical_gpu_used: bool
    readback_verified: bool
    source_kind: str = "S3_SOURCE_COMPILED_TO_WGSL"


@dataclass(frozen=True)
class EmpiricalDispatchDecision:
    target: str
    reason: str
    contract: GpuQualificationContract
    cpu_median_ms: float | None
    gpu_median_ms: float | None
    measured_ratio: float | None
    calibrated_only_for_exact_workload: bool = True
    automatic_production_dispatch_enabled: bool = False


def _valid_samples(values:tuple[float,...])->bool:
    return (len(values)>=7 and len(values)%2==1
            and all(type(x) in (float,int) and isfinite(x) and x>0 for x in values))


def choose_empirical_gpu_route(
    device:GpuDeviceInfo | None,
    *,
    host_fingerprint:str,
    s3_kernel_sha256:str,
    workload_kind:str,
    width:int,
    height:int,
    steps:int,
    precision:str,
    resident_between_steps:bool,
    evidence:GpuEmpiricalCalibration | None,
    element_bytes:int=4,
    num_buffers:int=2,
    failure_count:int=0,
    required_speedup:float=1.20,
)->EmpiricalDispatchDecision:
    """Make a safe *recommendation*, not a GPU launch.

    Never extrapolate one measured shape/host/device to new shapes.
    Fallback if any evidence is missing, unpaired or untrusted.
    """
    if (not isinstance(width,int) or isinstance(width,bool) or width<=0
            or not isinstance(height,int) or isinstance(height,bool) or height<=0
            or not isinstance(steps,int) or isinstance(steps,bool) or steps<1
            or not isinstance(host_fingerprint,str) or not host_fingerprint
            or not isinstance(s3_kernel_sha256,str) or len(s3_kernel_sha256)!=64
            or any(c not in "0123456789abcdef" for c in s3_kernel_sha256)
            or not isinstance(required_speedup,(int,float)) or isinstance(required_speedup,bool)
            or not isfinite(required_speedup) or required_speedup<1):
        raise GpuCalibrationError("INVALID_DISPATCH_REQUEST")
    if precision not in ("i32_exact","f32_tolerance","f64_strict"):
        raise GpuCalibrationError("UNSUPPORTED_PRECISION_MODE")
    if element_bytes not in (4,8) or type(num_buffers) is not int or num_buffers<1:
        raise GpuCalibrationError("INVALID_MEMORY_LAYOUT")
    count=width*height
    contract=qualify_gpu_workload(
        device_info=device,op_kind=workload_kind,
        num_elements=count,steps=steps,
        requires_f64=(precision=="f64_strict"),
        element_bytes=element_bytes,num_buffers=num_buffers,
        failure_count=failure_count,
        buffer_integrity_ok=True,
        result_validated=bool(evidence and evidence.s3_gpu_result_parity and evidence.readback_verified),
    )

    def cpu(reason,cm=None,gm=None):
        return EmpiricalDispatchDecision(
            "cpu",reason,contract,cm,gm,
            gm/cm if cm is not None and gm is not None else None,
        )

    if not (contract.gpu_device_qualified and contract.gpu_workload_qualified
            and contract.gpu_buffer_integrity and contract.gpu_fallback_available):
        return cpu("HARD_GPU_QUALIFICATION_REJECTED:"+contract.reason)
    if evidence is None:
        return cpu("NO_MATCHED_CALIBRATION")
    expected=(
        s3_kernel_sha256,host_fingerprint,device.name,workload_kind,
        width,height,steps,element_bytes,num_buffers,precision,resident_between_steps,
    )
    actual=(
        evidence.s3_kernel_sha256,evidence.host_fingerprint,evidence.device_name,
        evidence.workload_kind,evidence.width,evidence.height,evidence.steps,
        evidence.element_bytes,evidence.num_buffers,evidence.precision,
        evidence.resident_between_steps,
    )
    if actual!=expected:
        return cpu("CALIBRATION_SCOPE_MISMATCH")
    if (not evidence.s3_gpu_result_parity or not evidence.physical_gpu_used
            or not evidence.readback_verified or evidence.source_kind!="S3_SOURCE_COMPILED_TO_WGSL"):
        return cpu("UNVERIFIED_GPU_EVIDENCE")
    if not (_valid_samples(evidence.cpu_total_ms_samples)
            and _valid_samples(evidence.gpu_total_ms_samples)
            and len(evidence.cpu_total_ms_samples)==len(evidence.gpu_total_ms_samples)):
        return cpu("INSUFFICIENT_OR_INVALID_SAMPLES")
    cm=float(median(evidence.cpu_total_ms_samples))
    gm=float(median(evidence.gpu_total_ms_samples))
    if gm*required_speedup>=cm:
        return cpu("GPU_NOT_ENOUGH_FASTER_FOR_SAFETY_MARGIN",cm,gm)
    return EmpiricalDispatchDecision(
        "gpu","EXACT_WORKLOAD_PAIRED_MEASUREMENTS_AND_HARD_QUALIFICATION",
        contract,cm,gm,gm/cm,
    )
