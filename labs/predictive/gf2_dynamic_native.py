"""V10.3: certificate-gated variable-horizon native GF(2) S3 kernel.

Compiles a single S3 program (and S3-produced x86-64 assembly) with
runtime state and generations i64 parameters. No recompile per horizon.
The matrix is derived ONLY from a revalidated structural IR certificate.

The backend uses bitpacked W-column arrays and repeated squaring with
bounded memory. This is a separate opt-in experimental API, not automatic
IR optimizer, compiler default, or complete machine-code proof.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns

from bootstrap.s3.ffi_image import private_ffi_image
from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from labs.predictive.gf2_ir_certificate import (
    GF2CertificationError, GF2IRCertificate,
    certified_gf2_fast_forward, verify_gf2_certificate,
)
from labs.predictive.gf2_algorithm_selection import (
    emit_cyclic_polynomial_dynamic_s3,
    select_certified_gf2_algorithm,
)
from labs.predictive.gf2_sparse_codegen_v12 import emit_cyclic_polynomial_sparse_dynamic_s3
from labs.predictive.gf2_ctz_codegen_v13 import emit_cyclic_polynomial_ctz_dynamic_s3
from labs.predictive.gf2_ctz_inline_codegen_v13 import emit_cyclic_polynomial_ctz_inline_dynamic_s3
from bootstrap.s3.ir import IRModule
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


@dataclass(frozen=True)
class NativeGF2DynamicManifest:
    source_function: str
    width: int
    source_ir_sha256: str
    certificate_sha256: str
    generated_s3_sha256: str
    emitted_assembly_sha256: str
    native_shared_object_sha256: str
    native_smoke_checks: int
    compile_cold_end_to_end_ms: float
    codegen_kind: str = "EXPERIMENTAL_CERTIFIED_GF2_S3_NATIVE_DYNAMIC_HORIZON"
    horizon_compiled_in: bool = False
    s3_native_compiler_used: bool = True
    gcc_role: str = "ASSEMBLER_AND_LINKER_ONLY"
    automatic_compiler_promotion: bool = False
    selected_algorithm: str = "GF2_GENERIC_MATRIX"
    selection_proof_basis: str = "general proven GF(2) matrix"
    codegen_variant: str = "v11_baseline"


def emit_dynamic_gf2_s3(columns: tuple[int, ...], width: int) -> str:
    if type(width) is not int or not 1 <= width <= 32 or len(columns) != width:
        raise GF2CertificationError("INVALID_DYNAMIC_MATRIX_WIDTH")
    mask = (1 << width) - 1
    if any(type(col) is not int or not 0 <= col <= mask for col in columns):
        raise GF2CertificationError("INVALID_DYNAMIC_MATRIX_COLUMN")
    literal_cols = ", ".join(str(x) for x in columns)
    zero_cols = ", ".join("0" for _ in columns)
    return f"""fn gf2_apply_cols(cols: &[i64], state: i64, width: i64) -> i64:
    mut value: i64 = 0
    mut i: i64 = 0
    while i < width:
        mut bit: i64 = i64_and(i64_shr(state, i), 1)
        value = i64_xor(value, cols[i] * bit)
        i = i + 1
    return value

fn gf2_square_cols(power: &[i64], output: &mut [i64], width: i64) -> i64:
    mut i: i64 = 0
    while i < width:
        output[i] = gf2_apply_cols(power, power[i], width)
        i = i + 1
    return 0

export fn certified_step_dynamic(state: i64, generations: i64) -> i64:
    mut power: i64[{width}] = [{literal_cols}]
    mut scratch: i64[{width}] = [{zero_cols}]
    mut output: i64 = state
    mut e: i64 = generations
    mut i: i64 = 0
    mut unused: i64 = 0
    while e > 0:
        mut applied: i64 = gf2_apply_cols(&power, output, {width})
        mut flag: i64 = i64_and(e, 1)
        output = output + (applied - output) * flag
        e = e / 2
        unused = gf2_square_cols(&power, &mut scratch, {width})
        i = 0
        while i < {width}:
            power[i] = scratch[i]
            i = i + 1
    return output

export fn main() -> i64:
    return 0
"""


def _call_certified_step(shared_object: Path, state: int, generations: int) -> int:
    # The instruction budget belongs to a loaded image and is never reset by
    # a call, so each run gets its own private image and its own budget.
    with private_ffi_image(shared_object) as lib:
        lib.certified_step_dynamic.argtypes = [ctypes.c_int64, ctypes.c_int64]
        lib.certified_step_dynamic.restype = ctypes.c_int64
        return int(lib.certified_step_dynamic(state, generations))


class CertifiedGF2DynamicNative:
    def __init__(self, module: IRModule, cert: GF2IRCertificate,
                 temp: tempfile.TemporaryDirectory, shared_object: Path,
                 manifest: NativeGF2DynamicManifest, generated_s3_source: str):
        self._module = module
        self._certificate = cert
        self._temp = temp
        self._shared_object = shared_object
        self._closed = False
        self.manifest = manifest
        self.generated_s3_source = generated_s3_source

    def run(self, state: int, generations: int) -> int:
        if self._closed:
            raise GF2CertificationError("DYNAMIC_KERNEL_CLOSED")
        if not verify_gf2_certificate(self._module, self._certificate):
            raise GF2CertificationError("CERTIFICATE_BINDING_INVALID")
        if type(state) is not int or not 0 <= state < (1 << self._certificate.width):
            raise GF2CertificationError("INPUT_OUTSIDE_CERTIFIED_DOMAIN")
        if type(generations) is not int or not 0 <= generations <= (1 << 63) - 1:
            raise GF2CertificationError("GENERATIONS_OUTSIDE_CERTIFIED_DOMAIN")
        result = _call_certified_step(self._shared_object, state, generations)
        if not 0 <= result < (1 << self._certificate.width):
            raise GF2CertificationError("NATIVE_OUTPUT_OUT_OF_CERTIFIED_DOMAIN")
        return result

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._temp.cleanup()

    def __enter__(self):
        if self._closed:
            raise GF2CertificationError("DYNAMIC_KERNEL_CLOSED")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def compile_certified_gf2_dynamic(
    module: IRModule,
    certificate: GF2IRCertificate,
    *,
    enable_experimental: bool = False,
    max_instructions: int = 5_000_000,
    algorithm: str = "generic",
    codegen_variant: str = "v11_baseline",
) -> CertifiedGF2DynamicNative:
    start = perf_counter_ns()
    if enable_experimental is not True:
        raise GF2CertificationError("EXPERIMENTAL_OPT_IN_REQUIRED")
    if not verify_gf2_certificate(module, certificate):
        raise GF2CertificationError("CERTIFICATE_BINDING_INVALID")
    if type(max_instructions) is not int or not 1000 <= max_instructions <= 10_000_000:
        raise GF2CertificationError("INVALID_COMPILER_INSTRUCTION_BUDGET")

    if codegen_variant not in ("v11_baseline", "v12_sparse", "v13_ctz", "v13_ctz_inline"):
        raise GF2CertificationError("UNKNOWN_CODEGEN_VARIANT")
    selection = select_certified_gf2_algorithm(
        module, certificate, requested=algorithm,
    )
    if selection.selected == "GF2_CYCLIC_POLYNOMIAL":
        assert selection.circulant_polynomial is not None
        emitter = {
            "v11_baseline": emit_cyclic_polynomial_dynamic_s3,
            "v12_sparse": emit_cyclic_polynomial_sparse_dynamic_s3,
            "v13_ctz": emit_cyclic_polynomial_ctz_dynamic_s3,
            "v13_ctz_inline": emit_cyclic_polynomial_ctz_inline_dynamic_s3,
        }[codegen_variant]
        source = emitter(selection.circulant_polynomial, certificate.width)
    else:
        if codegen_variant != "v11_baseline":
            raise GF2CertificationError("SPARSE_REQUIRES_CYCLIC_PROOF")
        source = emit_dynamic_gf2_s3(certificate.columns, certificate.width)
    compiled = compile_source(
        source, optimization=OptimizationLevel.O1,
        predictive_exact=False, allow_fp_reassociation=False,
    )
    _, assembly_program = compiled.require_ordinary_artifacts()
    NativeToolchain.detect()
    assembly = X8664Backend.scientific(
        max_instructions=max_instructions,
    )._generate_ffi(assembly_program)

    temp = tempfile.TemporaryDirectory(prefix="s3_v10_gf2_dynamic_")
    try:
        root = Path(temp.name)
        (root / "dynamic.s3").write_text(source, encoding="utf-8")
        (root / "dynamic.s").write_text(assembly, encoding="utf-8")
        so = root / "dynamic.so"
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", str(root / "dynamic.s"), "-o", str(so)],
            capture_output=True, text=True, check=True, timeout=120,
        )
        mask = (1 << certificate.width) - 1
        states = {0, 1, 2 & mask, mask, 173 & mask, mask // 3}
        states.update(1 << i for i in range(certificate.width))
        horizons = (0, 1, 2, 3, 7, 31, 128, 4096, 1_000_000)
        checks = 0
        for n in horizons:
            for state in sorted(states):
                expected = certified_gf2_fast_forward(module, certificate, state, n)
                actual = _call_certified_step(so, state, n)
                checks += 1
                if actual != expected:
                    raise GF2CertificationError(
                        "DYNAMIC_NATIVE_SMOKE_FAIL",
                        f"state={state}; n={n}; expected={expected}; actual={actual}"
                    )
        sha256 = lambda blob: hashlib.sha256(blob).hexdigest()
        manifest = NativeGF2DynamicManifest(
            source_function=certificate.function,
            width=certificate.width,
            source_ir_sha256=certificate.ir_sha256,
            certificate_sha256=certificate.certificate_sha256,
            generated_s3_sha256=sha256(source.encode("utf-8")),
            emitted_assembly_sha256=sha256(assembly.encode("utf-8")),
            native_shared_object_sha256=sha256(so.read_bytes()),
            native_smoke_checks=checks,
            compile_cold_end_to_end_ms=round((perf_counter_ns()-start)/1e6, 4),
            selected_algorithm=selection.selected,
            selection_proof_basis=selection.proof_basis,
            codegen_variant=codegen_variant,
        )
        return CertifiedGF2DynamicNative(module, certificate, temp, so, manifest, source)
    except BaseException:
        temp.cleanup()
        raise
