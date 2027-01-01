"""Compare isolated LZ blocks with the V8 shared-history prototype."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import json
import os
import platform
import random
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

BLOCK_BYTES = 4096
BLOCK_COUNT = 128
INSTRUCTION_BUDGET = 50_000_000_000
PROBE_ASSEMBLY = r"""
.section .text
.globl s3c_v9_probe_budget_remaining
.type s3c_v9_probe_budget_remaining, @function
s3c_v9_probe_budget_remaining:
    mov rax, qword ptr [rip + __s3_instruction_remaining]
    ret
.size s3c_v9_probe_budget_remaining, .-s3c_v9_probe_budget_remaining
"""


def _source_blocks(root: Path, kind: str, history: int, checkpoint: int) -> list[bytes]:
    if kind == "source":
        corpus = root / "benchmarks/s3-compact-v4/corpus-data/files/projects/cpython-3.12.3"
        if not corpus.is_dir():
            raise FileNotFoundError(f"CPython corpus is missing: {corpus}")
        raw = bytearray()
        for path in sorted((item for item in corpus.rglob("*") if item.is_file()), key=lambda p: p.relative_to(corpus).as_posix()):
            with path.open("rb") as stream:
                while len(raw) < BLOCK_BYTES * BLOCK_COUNT:
                    chunk = stream.read(BLOCK_BYTES * BLOCK_COUNT - len(raw))
                    if not chunk:
                        break
                    raw.extend(chunk)
            if len(raw) >= BLOCK_BYTES * BLOCK_COUNT:
                break
        if len(raw) != BLOCK_BYTES * BLOCK_COUNT:
            raise ValueError("CPython corpus did not provide the requested source sample")
        return [bytes(raw[i:i + BLOCK_BYTES]) for i in range(0, len(raw), BLOCK_BYTES)]

    blocks = [random.Random(0xD1C7 + index).randbytes(BLOCK_BYTES) for index in range(BLOCK_COUNT)]
    distance_blocks = 1 if history == 4096 else 7
    # Fixed target positions avoid every 8- and 32-block checkpoint boundary.
    for target in range(15, BLOCK_COUNT, 16):
        blocks[target] = blocks[target - distance_blocks]
    return blocks


def _rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _current_rss_bytes() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return _rss_bytes()


def _install_engine_probe(native_engine) -> None:
    original = native_engine.generate_ffi_assembly

    def generate_with_probe(program, **kwargs):
        assembly = original(program, **kwargs)
        if "__s3_instruction_remaining:" not in assembly:
            raise RuntimeError("native S3 instruction counter symbol missing")
        return assembly + PROBE_ASSEMBLY

    native_engine.generate_ffi_assembly = generate_with_probe


def _compile_dictionary(cache_dir: Path):
    dictionary = importlib.import_module("test_s3_compact_v8_dictionary")
    from bootstrap.s3.backends.x86_64 import NativeToolchain, generate_ffi_assembly
    from bootstrap.s3.pipeline import compile_sources

    source_path = ROOT / "benchmarks/s3-compact-v8/dictionary/shared_dictionary.s3"
    compilation = compile_sources(
        {"native_shared_dictionary.s3": source_path.read_text(encoding="utf-8")},
        "O0",
        entry_module="s3_compact_native_shared_dictionary",
    )
    if compilation.assembly is None:
        raise RuntimeError("shared dictionary did not produce native assembly")
    assembly = generate_ffi_assembly(compilation.assembly, max_instructions=INSTRUCTION_BUDGET)
    library_path = cache_dir / "dictionary.so"
    NativeToolchain.detect().build_shared(assembly + PROBE_ASSEMBLY, library_path)
    library = ctypes.CDLL(str(library_path))
    encode = getattr(library, "__s3mod_s3_compact_native_shared_dictionary__s3_shared_dictionary_encode")
    encode.argtypes = [dictionary.P_I16, dictionary.I64, dictionary.P_I16, dictionary.I64, dictionary.P_I64, dictionary.I64]
    encode.restype = dictionary.I64
    decode = getattr(library, "__s3mod_s3_compact_native_shared_dictionary__s3_shared_dictionary_decode")
    decode.argtypes = [dictionary.P_I16, dictionary.I64, dictionary.P_I16, dictionary.I64, dictionary.P_I64, dictionary.I64]
    decode.restype = dictionary.I64
    getter = library.s3c_v9_probe_budget_remaining
    getter.argtypes = []
    getter.restype = ctypes.c_int64
    return dictionary, library, (encode, decode), getter


def run_child(args: argparse.Namespace) -> dict:
    root = Path(args.source_root).resolve(strict=True)
    blocks = _source_blocks(root, args.pattern, args.history, args.checkpoint)
    raw_bytes = sum(map(len, blocks))
    before_rss = _current_rss_bytes()
    input_sha256 = hashlib.sha256(b"".join(blocks)).hexdigest()

    if args.mode == "independent":
        import s3_compact.native_engine as native_engine

        _install_engine_probe(native_engine)
        from s3_compact.native_engine import NativeS3Engine, NATIVE_INSTRUCTION_BUDGET
        if NATIVE_INSTRUCTION_BUDGET != INSTRUCTION_BUDGET:
            raise RuntimeError("unexpected production instruction budget")
        engine = NativeS3Engine(max_block_bytes=BLOCK_BYTES)
        getter = engine._native.library.s3c_v9_probe_budget_remaining
        getter.argtypes = []
        getter.restype = ctypes.c_int64
        ready_rss = _current_rss_bytes()
        start_instructions = int(getter())
        encode_cpu = time.process_time()
        encode_wall = time.perf_counter()
        encoded = [engine.encode_lz_extended(block, window_size=args.history, chain_limit=8) for block in blocks]
        encode_wall_seconds = time.perf_counter() - encode_wall
        encode_cpu_seconds = time.process_time() - encode_cpu
        encoded_instructions = start_instructions - int(getter())
        encoded_rss = _current_rss_bytes()
        token_bytes = sum(len(payload) for _, payload in encoded)
        framed_bytes = token_bytes + len(blocks) * 54
        decode_start = int(getter())
        decode_cpu = time.process_time()
        decode_wall = time.perf_counter()
        decoded = [engine.decode_lz_extended(codec_id, payload, len(block)) for block, (codec_id, payload) in zip(blocks, encoded)]
        decode_wall_seconds = time.perf_counter() - decode_wall
        decode_cpu_seconds = time.process_time() - decode_cpu
        decode_instructions = decode_start - int(getter())
        decoded_rss = _current_rss_bytes()
        if decoded != blocks:
            raise RuntimeError("independent block decode mismatch")
        replay_start = int(getter())
        replay_cpu = time.process_time()
        replay_wall = time.perf_counter()
        replayed = engine.decode_lz_extended(encoded[-1][0], encoded[-1][1], len(blocks[-1]))
        replay_wall_seconds = time.perf_counter() - replay_wall
        replay_cpu_seconds = time.process_time() - replay_cpu
        replay_instructions = replay_start - int(getter())
        if replayed != blocks[-1]:
            raise RuntimeError("independent random-access decode mismatch")
        replay_rss = _current_rss_bytes()
    else:
        dictionary, library, native, getter = _compile_dictionary(Path(args.cache_dir))
        codec_cls = dictionary.NativeSharedDictionaryCodec
        config = {
            "history_limit": args.history,
            "checkpoint_interval": args.checkpoint,
            "max_block_bytes": BLOCK_BYTES,
            "chain_limit": 8,
        }
        encoder = codec_cls(native, **config)
        ready_rss = _current_rss_bytes()
        start_instructions = int(getter())
        encode_cpu = time.process_time()
        encode_wall = time.perf_counter()
        frames = [encoder.encode_block(block) for block in blocks]
        encode_wall_seconds = time.perf_counter() - encode_wall
        encode_cpu_seconds = time.process_time() - encode_cpu
        encoded_instructions = start_instructions - int(getter())
        encoded_rss = _current_rss_bytes()
        framed_bytes = sum(len(frame.payload) for frame in frames)
        token_bytes = sum(len(frame.payload) - dictionary.HEADER.size for frame in frames)
        decoder = codec_cls(native, **config)
        decode_start = int(getter())
        decode_cpu = time.process_time()
        decode_wall = time.perf_counter()
        decoded = [decoder.decode_block(frame, len(block)) for block, frame in zip(blocks, frames)]
        decode_wall_seconds = time.perf_counter() - decode_wall
        decode_cpu_seconds = time.process_time() - decode_cpu
        decode_instructions = decode_start - int(getter())
        decoded_rss = _current_rss_bytes()
        if decoded != blocks:
            raise RuntimeError("shared dictionary sequential decode mismatch")
        target = len(frames) - 1
        replay_start = int(getter())
        replay_cpu = time.process_time()
        replay_wall = time.perf_counter()
        replayed, replay_blocks = dictionary.decode_range_from_checkpoint(native, frames, target, **config)
        replay_wall_seconds = time.perf_counter() - replay_wall
        replay_cpu_seconds = time.process_time() - replay_cpu
        replay_instructions = replay_start - int(getter())
        if replayed != blocks[target]:
            raise RuntimeError("checkpoint replay decode mismatch")
        replay_rss = _current_rss_bytes()
        frames_for_count = frames

    codec_counts = {}
    if args.mode == "independent":
        for codec_id, _ in encoded:
            codec_counts[str(codec_id)] = codec_counts.get(str(codec_id), 0) + 1
        replay_blocks = 1
        replay_wall_seconds = 0.0
        replay_cpu_seconds = 0.0
        replay_instructions = 0
    else:
        for frame in frames_for_count:
            mode = dictionary.HEADER.unpack_from(frame.payload)[2]
            codec_counts[str(mode)] = codec_counts.get(str(mode), 0) + 1

    return {
        "status": "PASS",
        "mode": args.mode,
        "pattern": args.pattern,
        "history_bytes": args.history,
        "checkpoint_interval": args.checkpoint,
        "block_count": len(blocks),
        "block_bytes": BLOCK_BYTES,
        "raw_bytes": raw_bytes,
        "input_sha256": input_sha256,
        "token_bytes": token_bytes,
        "framed_bytes": framed_bytes,
        "codec_counts": codec_counts,
        "encode_wall_seconds": encode_wall_seconds,
        "encode_cpu_seconds": encode_cpu_seconds,
        "encode_instructions": encoded_instructions,
        "decode_wall_seconds": decode_wall_seconds,
        "decode_cpu_seconds": decode_cpu_seconds,
        "decode_instructions": decode_instructions,
        "replay_target_index": len(blocks) - 1,
        "replay_blocks": replay_blocks,
        "replay_wall_seconds": replay_wall_seconds,
        "replay_cpu_seconds": replay_cpu_seconds,
        "replay_instructions": replay_instructions,
        "rss_before_setup_bytes": before_rss,
        "rss_ready_bytes": ready_rss,
        "rss_after_encode_bytes": encoded_rss,
        "rss_after_decode_bytes": decoded_rss,
        "rss_after_replay_bytes": replay_rss,
        "peak_rss_bytes": _rss_bytes(),
        "decoded_sha256": hashlib.sha256(b"".join(decoded)).hexdigest(),
    }


def run_parent(args: argparse.Namespace) -> dict:
    source_root = Path(args.source_root).resolve(strict=True)
    cases = []
    with tempfile.TemporaryDirectory(prefix="s3c-v9-dictionary-cache-") as cache_dir:
        for pattern in ("long_distance", "source"):
            for history in (4096, 32768):
                for checkpoint in (8, 32):
                    for mode in ("independent", "shared"):
                        command = [
                            sys.executable, str(Path(__file__).resolve()), "--child",
                            "--source-root", str(source_root), "--cache-dir", cache_dir,
                            "--pattern", pattern, "--history", str(history),
                            "--checkpoint", str(checkpoint), "--mode", mode,
                        ]
                        try:
                            completed = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout, check=False)
                            record = json.loads(completed.stdout.splitlines()[-1]) if completed.stdout else {"status": "FAILED", "stderr": completed.stderr[-4000:]}
                            if completed.returncode != 0:
                                record["status"] = "FAILED"
                                record["stderr"] = completed.stderr[-4000:]
                        except (subprocess.TimeoutExpired, json.JSONDecodeError) as error:
                            record = {"status": "TIMEOUT_OR_INVALID_OUTPUT", "error": str(error)}
                        cases.append(record)
                        print(json.dumps({key: record.get(key) for key in ("status", "mode", "pattern", "history_bytes", "checkpoint_interval", "framed_bytes")}, sort_keys=True), flush=True)

    comparison = []
    for pattern in ("long_distance", "source"):
        for history in (4096, 32768):
            for checkpoint in (8, 32):
                pair = [case for case in cases if case.get("status") == "PASS" and case.get("pattern") == pattern and case.get("history_bytes") == history and case.get("checkpoint_interval") == checkpoint]
                independent = next((case for case in pair if case.get("mode") == "independent"), None)
                shared = next((case for case in pair if case.get("mode") == "shared"), None)
                if independent is None or shared is None:
                    continue
                comparison.append({
                    "pattern": pattern,
                    "history_bytes": history,
                    "checkpoint_interval": checkpoint,
                    "independent_framed_bytes": independent["framed_bytes"],
                    "shared_framed_bytes": shared["framed_bytes"],
                    "framed_byte_reduction_percent": round(100 * (independent["framed_bytes"] - shared["framed_bytes"]) / independent["framed_bytes"], 2),
                    "independent_encode_cpu_seconds": independent["encode_cpu_seconds"],
                    "shared_encode_cpu_seconds": shared["encode_cpu_seconds"],
                    "encode_cpu_ratio_shared_over_independent": round(shared["encode_cpu_seconds"] / max(independent["encode_cpu_seconds"], 1e-9), 2),
                    "independent_encode_instructions": independent["encode_instructions"],
                    "shared_encode_instructions": shared["encode_instructions"],
                    "encode_instruction_ratio_shared_over_independent": round(shared["encode_instructions"] / max(independent["encode_instructions"], 1), 2),
                    "independent_decode_cpu_seconds": independent["decode_cpu_seconds"],
                    "shared_decode_cpu_seconds": shared["decode_cpu_seconds"],
                    "replay_blocks": shared["replay_blocks"],
                    "replay_cpu_seconds": shared["replay_cpu_seconds"],
                    "replay_instructions": shared["replay_instructions"],
                    "independent_peak_rss_bytes": independent["peak_rss_bytes"],
                    "shared_peak_rss_bytes": shared["peak_rss_bytes"],
                    "independent_rss_ready_bytes": independent["rss_ready_bytes"],
                    "shared_rss_ready_bytes": shared["rss_ready_bytes"],
                    "independent_rss_after_encode_bytes": independent["rss_after_encode_bytes"],
                    "shared_rss_after_encode_bytes": shared["rss_after_encode_bytes"],
                    "independent_rss_after_replay_bytes": independent["rss_after_replay_bytes"],
                    "shared_rss_after_replay_bytes": shared["rss_after_replay_bytes"],
                })

    report = {
        "campaign": "S3_COMPACT_V9",
        "experiment": "shared_dictionary_isolated_comparison",
        "scope": "128 blocks x 4096 bytes per case; source case is the first 512 KiB in canonical CPython corpus path order",
        "normalized_independent_framing_bytes": 54,
        "memory_metric": "current VmRSS after setup, encode, and decode per isolated child; peak RSS also reported and includes compiler/runtime setup",
        "comparison": comparison,
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/s3-compact-v9/dictionary_comparison.json")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--pattern", choices=("long_distance", "source"), default="source")
    parser.add_argument("--history", type=int, default=4096)
    parser.add_argument("--checkpoint", type=int, default=8)
    parser.add_argument("--mode", choices=("independent", "shared"), default="independent")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.child:
        os.environ["S3_COMPACT_NATIVE_CACHE_DIR"] = args.cache_dir
        os.environ["S3_COMPACT_NATIVE_CACHE"] = "1"
        result = run_child(args)
        print(json.dumps(result, sort_keys=True), flush=True)
        return 0
    report = run_parent(args)
    failed = sum(case.get("status") != "PASS" for case in report["cases"])
    print(json.dumps({"cases": len(report["cases"]), "failed": failed, "output": str(args.output.resolve())}, sort_keys=True))
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
