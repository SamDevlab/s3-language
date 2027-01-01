"""V12 experimental source-IR-certified checked-i64 progression -> S3 native.

For update(x)=x+delta, emit S3 code computing x+N*delta in O(1) word
arithmetic when the signed product fits. Guard all signed-i64 checked
operations from Python before native call, and fall back to the exact
mathematical checked reference when N*delta overflows i64 but the final
result would be valid. No uncontrolled native execution or compiler
default changes. GCC only assembles/links S3-generated x86-64.
"""
from __future__ import annotations
import ctypes
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns
from bootstrap.s3.backends.x86_64 import NativeToolchain,X8664Backend
from bootstrap.s3.pipeline import compile_source,OptimizationLevel
from bootstrap.s3.ir import IRModule
from labs.predictive.verified_i64_progression import (
    MAX_I64,MIN_I64,I64ProgressionCertificate,I64ProgressionProofError,
    verify_i64_progression_certificate,calculate_checked_progression,
)


@dataclass(frozen=True)
class NativeI64ProgressionManifest:
    delta:int
    original_ir_sha256:str
    certificate_sha256:str
    generated_s3_sha256:str
    assembly_sha256:str
    native_shared_object_sha256:str
    smoke_checks:int
    cold_build_ms:float
    codegen_origin:str="S3_X86_64_NATIVE_NOT_GCC_MATH_COMPILER"
    automatic_production_pass:bool=False
    opt_in_required:bool=True


def emit_checked_i64_progression_s3(delta:int)->str:
    if type(delta) is not int or not MIN_I64<=delta<=MAX_I64 or delta==MIN_I64:
        raise I64ProgressionProofError("DELTA_NOT_EMITTABLE_AS_I64")
    if delta>=0:
        exp=(f"state + generations * {delta}" if delta else "state")
    else:
        exp=f"state - generations * {-delta}"
    return f"""export fn certified_step_dynamic(state: i64, generations: i64) -> i64:
    return {exp}
export fn main() -> i64:
    return 0
"""


class CertifiedI64NativeProgression:
    def __init__(self,module:IRModule,cert:I64ProgressionCertificate,
                 temp:tempfile.TemporaryDirectory,lib:ctypes.CDLL,
                 manifest:NativeI64ProgressionManifest,source:str):
        self._module=module
        self._cert=cert
        self._temp=temp
        self._lib=lib
        self._closed=False
        self.manifest=manifest
        self.generated_s3_source=source
        self._native_calls=0
        self._python_fallback_calls=0

    @property
    def native_calls(self):
        return self._native_calls

    @property
    def exact_python_fallback_calls(self):
        return self._python_fallback_calls

    def run(self,state:int,steps:int)->int:
        if self._closed:
            raise I64ProgressionProofError("NATIVE_KERNEL_CLOSED")
        # Re-derive the source-IR proof for each public call, not just
        # the certificate's claimed status.
        result=calculate_checked_progression(self._module,self._cert,state,steps)
        if not MIN_I64<=steps*self._cert.delta<=MAX_I64:
            # Mathematically valid update, but native product would trap.
            # Cannot silently return a bogus value or overapproximation.
            self._python_fallback_calls+=1
            return result
        native=int(self._lib.certified_step_dynamic(state,steps))
        if native!=result:
            raise I64ProgressionProofError("NATIVE_OUTPUT_MISMATCH")
        self._native_calls+=1
        return native

    def close(self):
        if not self._closed:
            self._closed=True
            self._temp.cleanup()

    def __enter__(self):
        if self._closed:
            raise I64ProgressionProofError("NATIVE_KERNEL_CLOSED")
        return self

    def __exit__(self,*_):
        self.close()


def compile_certified_i64_native(
    module:IRModule,cert:I64ProgressionCertificate,
    *,enable_experimental:bool=False,
    max_instructions:int=1_000_000,
)->CertifiedI64NativeProgression:
    t0=perf_counter_ns()
    if enable_experimental is not True:
        raise I64ProgressionProofError("EXPERIMENTAL_OPT_IN_REQUIRED")
    if not verify_i64_progression_certificate(module,cert):
        raise I64ProgressionProofError("CERTIFICATE_BINDING_INVALID")
    if type(max_instructions) is not int or not 1000<=max_instructions<=10_000_000:
        raise I64ProgressionProofError("INVALID_COMPILER_BUDGET")
    source=emit_checked_i64_progression_s3(cert.delta)
    result=compile_source(
        source,optimization=OptimizationLevel.O1,
        predictive_exact=False,allow_fp_reassociation=False,
    )
    _,assembly_program=result.require_ordinary_artifacts()
    NativeToolchain.detect()
    assembly=X8664Backend.scientific(max_instructions=max_instructions)._generate_ffi(assembly_program)
    temp=tempfile.TemporaryDirectory(prefix="s3_v12_progression_")
    try:
        root=Path(temp.name)
        (root/"native.s3").write_text(source,encoding="utf-8")
        (root/"native.s").write_text(assembly,encoding="utf-8")
        so=root/"native.so"
        subprocess.run(
            ["gcc","-shared","-fPIC","-O2",str(root/"native.s"),"-o",str(so)],
            check=True,capture_output=True,text=True,timeout=120,
        )
        lib=ctypes.CDLL(str(so))
        lib.certified_step_dynamic.argtypes=[ctypes.c_int64,ctypes.c_int64]
        lib.certified_step_dynamic.restype=ctypes.c_int64
        checks=0
        for state in (-1024,-17,-1,0,1,17,1024,MIN_I64+2048,MAX_I64-2048):
            for n in (0,1,2,3,7,31):
                try:
                    expected=calculate_checked_progression(module,cert,state,n)
                except I64ProgressionProofError as err:
                    if err.code=="CHECKED_I64_OVERFLOW":
                        continue
                    raise
                if not MIN_I64<=n*cert.delta<=MAX_I64:
                    continue
                native=int(lib.certified_step_dynamic(state,n))
                if native!=expected:
                    raise I64ProgressionProofError("NATIVE_DIFFERENTIAL_SMOKE_FAIL")
                checks+=1
        if checks<10:
            raise I64ProgressionProofError("INSUFFICIENT_NATIVE_SMOKE")
        digest=lambda b:sha256(b).hexdigest()
        manifest=NativeI64ProgressionManifest(
            delta=cert.delta,
            original_ir_sha256=cert.ir_sha256,
            certificate_sha256=cert.certificate_sha256,
            generated_s3_sha256=digest(source.encode()),
            assembly_sha256=digest(assembly.encode()),
            native_shared_object_sha256=digest(so.read_bytes()),
            smoke_checks=checks,
            cold_build_ms=round((perf_counter_ns()-t0)/1e6,4),
        )
        return CertifiedI64NativeProgression(module,cert,temp,lib,manifest,source)
    except BaseException:
        temp.cleanup()
        raise
