"""S3 V10.2: opt-in, certificate-gated GF(2) native specialization.

A *fixed-horizon* GF(2) linear map is derived from a reverified S3 IR
certificate. We emit actual S3 source for the resulting bit-column map
and compile it through the existing S3 frontend, optimizer, x86-64
backend and GCC assembler/linker. This is NOT an automatic IR compiler
pass, NOT a general dynamic-N runtime and NOT a formal proof of the
native backend's code generation.

Every public call rechecks certificate binding to the original S3 IR
and validates its input domain. No default compiler flags are changed.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from labs.predictive.gf2_ir_certificate import (
    GF2CertificationError,
    GF2IRCertificate,
    certified_gf2_fast_forward,
    verify_gf2_certificate,
)
from bootstrap.s3.ir import IRModule
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


@dataclass(frozen=True)
class NativeGF2SpecializationManifest:
    source_function: str
    width: int
    fixed_generations: int
    source_ir_sha256: str
    certificate_sha256: str
    generated_s3_sha256: str
    emitted_assembly_sha256: str
    native_shared_object_sha256: str
    native_smoke_checks: int = 0
    compile_cold_end_to_end_ms: float = 0.0
    codegen_kind: str = "EXPLICIT_OPT_IN_FIXED_HORIZON_S3_NATIVE_SPECIALIZATION"
    compiler_integration_status: str = "S3_NATIVE_BACKEND_USED_NOT_PIPELINE_OPTIMIZER"
    correctness_class: str = "SOURCE_IR_PROOF_PLUS_BOUNDED_NATIVE_DIFFERENTIAL_TESTS"
    exact_reproof_on_every_public_call: bool = True
    automatic_compiler_promotion: bool = False


def _emit_s3_specialization(columns: tuple[int, ...], width: int) -> str:
    if len(columns) != width:
        raise GF2CertificationError("MISMATCHED_COLUMN_WIDTH")
    mask = (1 << width) - 1
    if any(type(col) is not int or col < 0 or col > mask for col in columns):
        raise GF2CertificationError("INVALID_COLUMN_DOMAIN")
    src = [
        "export fn certified_step_n(x: i64) -> i64:",
        "    mut acc: i64 = 0",
    ]
    for i, value in enumerate(columns):
        if not value:
            continue
        # Input bit_i is 0 or 1; multiplication by value cannot overflow i64
        # because width<=32 and thus value<=2**32-1.
        src.append(
            f"    acc = i64_xor(acc, i64_and(i64_shr(x, {i}), 1) * {value})"
        )
    src.extend([
        "    return acc",
        "",
        "export fn main() -> i64:",
        "    return 0",
        "",
    ])
    return "\n".join(src)


class CertifiedGF2NativeSpecialization:
    """Checked client for one fixed-horizon native S3 specialization.

    Instances own a private temporary directory containing generated source,
    S3-produced assembly and the ELF shared library. This is experimental.
    """

    def __init__(
        self,
        module: IRModule,
        certificate: GF2IRCertificate,
        fixed_generations: int,
        temp: tempfile.TemporaryDirectory,
        library: ctypes.CDLL,
        manifest: NativeGF2SpecializationManifest,
        generated_source: str,
    ) -> None:
        self._module = module
        self._certificate = certificate
        self._generations = fixed_generations
        self._tmp = temp
        self._library = library
        self._closed = False
        self.manifest = manifest
        self.generated_s3_source = generated_source

    def run(self, state: int) -> int:
        """Reverify the original S3 IR source proof before native execution."""
        if self._closed:
            raise GF2CertificationError("SPECIALIZATION_CLOSED")
        if not verify_gf2_certificate(self._module, self._certificate):
            raise GF2CertificationError("CERTIFICATE_BINDING_INVALID")
        if type(state) is not int or not 0 <= state < (1 << self._certificate.width):
            raise GF2CertificationError("INPUT_OUTSIDE_CERTIFIED_DOMAIN")
        result = int(self._library.certified_step_n(state))
        if not 0 <= result < (1 << self._certificate.width):
            raise GF2CertificationError("NATIVE_OUTPUT_OUT_OF_CERTIFIED_DOMAIN")
        return result

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._tmp.cleanup()

    def __enter__(self) -> "CertifiedGF2NativeSpecialization":
        if self._closed:
            raise GF2CertificationError("SPECIALIZATION_CLOSED")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def compile_certified_gf2_native(
    module: IRModule,
    certificate: GF2IRCertificate,
    fixed_generations: int,
    *,
    enable_experimental: bool = False,
    max_instructions: int = 1_000_000,
) -> CertifiedGF2NativeSpecialization:
    """Explicitly opt in to compiling a *new* native S3 specialization.

    This is separate from the normal S3 compile_source pipeline, which
    continues to have predictive_exact=OFF. No silent IR rewriting.
    """
    t_start = perf_counter_ns()
    if enable_experimental is not True:
        raise GF2CertificationError("EXPERIMENTAL_OPT_IN_REQUIRED")
    if not verify_gf2_certificate(module, certificate):
        raise GF2CertificationError("CERTIFICATE_BINDING_INVALID")
    if (type(fixed_generations) is not int or not 0 <= fixed_generations <= (1 << 63) - 1):
        raise GF2CertificationError("GENERATIONS_OUTSIDE_CERTIFIED_DOMAIN")
    if type(max_instructions) is not int or not 1000 <= max_instructions <= 10_000_000:
        raise GF2CertificationError("INVALID_COMPILER_INSTRUCTION_BUDGET")

    # Certificate is rederived for every basis vector by the proof-gated
    # helper. Generates the actual columns of A ** fixed_generations.
    columns = tuple(
        certified_gf2_fast_forward(module, certificate, 1 << i, fixed_generations)
        for i in range(certificate.width)
    )
    generated_source = _emit_s3_specialization(columns, certificate.width)
    compiled = compile_source(
        generated_source,
        optimization=OptimizationLevel.O1,
        predictive_exact=False,
        allow_fp_reassociation=False,
    )
    _, assembly_program = compiled.require_ordinary_artifacts()
    NativeToolchain.detect()
    assembly = X8664Backend.scientific(
        max_instructions=max_instructions,
    )._generate_ffi(assembly_program)

    temp = tempfile.TemporaryDirectory(prefix="s3_v10_certified_native_")
    try:
        directory = Path(temp.name)
        source_path = directory / "certified.s3"
        assembly_path = directory / "certified.s"
        so_path = directory / "libcertified.so"
        source_path.write_text(generated_source, encoding="utf-8")
        assembly_path.write_text(assembly, encoding="utf-8")
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", str(assembly_path), "-o", str(so_path)],
            check=True, capture_output=True, text=True, timeout=120,
        )
        library = ctypes.CDLL(str(so_path))
        library.certified_step_n.argtypes = [ctypes.c_int64]
        library.certified_step_n.restype = ctypes.c_int64
        # Bound, deterministic codegen smoke checks; NOT a native proof.
        # The structural proof is separately rederived from the input IR.
        width_mask = (1 << certificate.width) - 1
        smoke_states = {0, 1, width_mask, width_mask >> 1, 173 & width_mask,
                        width_mask // 3, width_mask // 5}
        smoke_states.update(1 << i for i in range(certificate.width))
        for state in sorted(smoke_states):
            expected = certified_gf2_fast_forward(
                module, certificate, state, fixed_generations
            )
            result = int(library.certified_step_n(state))
            if result != expected:
                raise GF2CertificationError(
                    "NATIVE_DIFFERENTIAL_SMOKE_FAIL",
                    f"state={state}; actual={result}; expected={expected}",
                )
        digest = lambda blob: hashlib.sha256(blob).hexdigest()
        manifest = NativeGF2SpecializationManifest(
            source_function=certificate.function,
            width=certificate.width,
            fixed_generations=fixed_generations,
            source_ir_sha256=certificate.ir_sha256,
            certificate_sha256=certificate.certificate_sha256,
            generated_s3_sha256=digest(generated_source.encode("utf-8")),
            emitted_assembly_sha256=digest(assembly.encode("utf-8")),
            native_shared_object_sha256=digest(so_path.read_bytes()),
            native_smoke_checks=len(smoke_states),
            compile_cold_end_to_end_ms=round(
                (perf_counter_ns() - t_start) / 1_000_000, 4
            ),
        )
        return CertifiedGF2NativeSpecialization(
            module, certificate, fixed_generations, temp, library, manifest,
            generated_source,
        )
    except BaseException:
        temp.cleanup()
        raise
