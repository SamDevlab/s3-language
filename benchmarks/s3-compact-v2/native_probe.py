"""Compile and execute both S3 Compact kernels with the Linux x86-64 backend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _wrapper(module: str, *, lz77: bool) -> str:
    if lz77:
        encode_name = "s3c_lz77_encode_block"
        decode_name = "s3c_lz77_decode_block"
        encode_call = "s3c_lz77_encode_block(&raw, 255)"
        decoder_call = "s3c_lz77_decode_block(&tokens, bytes_len(&raw))"
        codec_id = 2
        value_expression = "65"
    else:
        encode_name = "s3c_encode_block"
        decode_name = "s3c_decode_block"
        encode_call = "s3c_encode_block(&raw)"
        decoder_call = "s3c_decode_block(&encoded, bytes_len(&raw))"
        codec_id = 1
        value_expression = "65"
    token_prepare = """    mut tokens: bytes = bytes_new(160)
    mut token_index: i64 = 1
    while token_index < bytes_len(&encoded):
        discard bytes_push(&mut tokens, bytes_get(&encoded, token_index))
        token_index = token_index + 1
""" if lz77 else ""
    return f"""module app
from {module} import {encode_name}, {decode_name}
fn main() -> i64:
    mut raw: bytes = bytes_new(160)
    mut i: i64 = 0
    while i < 160:
        discard bytes_push(&mut raw, {value_expression})
        i = i + 1
    mut encoded: bytes = {encode_call}
    match bytes_get(&encoded, 0) <=> {codec_id}:
        -1:
            return 1
        0:
            discard bytes_len(&encoded)
        1:
            return 1
{token_prepare}    mut decoded: bytes = {decoder_call}
    match bytes_get(&decoded, 0) <=> 0:
        -1:
            return 2
        0:
            discard bytes_len(&decoded)
        1:
            return 2
    mut check_index: i64 = 0
    while check_index < 160:
        match bytes_get(&decoded, check_index + 1) <=> bytes_get(&raw, check_index):
            -1:
                return 3
            0:
                discard bytes_len(&raw)
            1:
                return 3
        check_index = check_index + 1
    return 0
"""


def _probe(module: str, source_name: str, *, lz77: bool, root: Path) -> dict[str, object]:
    from bootstrap.s3.backends.x86_64 import NativeToolchain, generate_native_assembly
    from bootstrap.s3.codegen import generate_assembly
    from bootstrap.s3.pipeline import compile_sources

    source = (root / "s3_compact" / source_name).read_text(encoding="utf-8")
    sources = {"app.s3": _wrapper(module, lz77=lz77), "codec.s3": source}
    compilation = compile_sources(sources, "O0", entry_module="app")
    if compilation.ir is None:
        raise RuntimeError("the source set produced no ordinary IR")
    assembly = generate_native_assembly(generate_assembly(compilation.ir))
    toolchain = NativeToolchain.detect()
    with tempfile.TemporaryDirectory(prefix="s3c-v2-native-") as temporary:
        executable = toolchain.build(assembly, Path(temporary) / "codec-probe")
        completed = toolchain.run(executable, timeout=30)
    return {
        "status": "complete" if completed.returncode == 0 and completed.stdout == "program returned: 0\n" else "failed",
        "compiler": toolchain.compiler,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "codec_roundtrip_verified": completed.returncode == 0 and completed.stdout == "program returned: 0\n",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("benchmarks/s3-compact-v2/native-probe.json"))
    args = parser.parse_args()
    results = {}
    for name, module, source, lz77 in (
        ("RLE", "s3_compact_rle", "rle.s3", False),
        ("LZ77", "s3_compact_lz77", "lz77.s3", True),
    ):
        try:
            results[name] = _probe(module, source, lz77=lz77, root=ROOT)
        except Exception as error:  # Keep one backend failure from hiding the other probe result.
            results[name] = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "codec_roundtrip_verified": False,
            }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "1.0.0",
        "host": platform.platform(),
        "machine": platform.machine(),
        "runner": "Linux x86-64 isolated toolchain probe",
        "claim_scope": "native build plus S3 codec round-trip smoke only; not a performance comparison",
        "results": results,
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"report: {output}")
    return 0 if all(item.get("codec_roundtrip_verified") for item in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
