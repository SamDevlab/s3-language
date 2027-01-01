"""Run deterministic, size-bounded malformed-packet fuzzing on native LZ decode."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import random
import resource
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.memory_mib < 128 or args.cases < 1 or args.max_packet_bytes < 1:
        raise ValueError("fuzz bounds must be positive and at least 128 MiB")
    memory_bytes = args.memory_mib * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    os.environ["S3_COMPACT_NATIVE_CACHE"] = "1"
    from s3_compact.codec import CodecError
    from s3_compact.native_engine import LZ_EXT_CODEC, NATIVE_INSTRUCTION_BUDGET, NativeS3Engine

    engine = NativeS3Engine(max_block_bytes=1 << 20)
    random_source = random.Random(args.seed)
    outcomes: Counter[str] = Counter()
    unexpected: list[dict[str, Any]] = []
    total_payload_bytes = 0
    started = time.perf_counter()
    cpu_started = time.process_time()
    for index in range(args.cases):
        payload_size = random_source.randrange(args.max_packet_bytes + 1)
        expected_size = random_source.randrange(args.max_packet_bytes + 1)
        payload = random_source.randbytes(payload_size)
        total_payload_bytes += payload_size
        try:
            decoded = engine.decode_lz_extended(LZ_EXT_CODEC, payload, expected_size)
            if len(decoded) != expected_size:
                unexpected.append({"case": index, "kind": "length_mismatch", "actual": len(decoded), "expected": expected_size})
                outcomes["UNEXPECTED_LENGTH_MISMATCH"] += 1
            else:
                outcomes["ACCEPTED_VALID_SHAPE"] += 1
        except CodecError:
            outcomes["REJECTED_CODEC_ERROR"] += 1
        except Exception as error:
            unexpected.append({"case": index, "kind": type(error).__name__, "message": str(error)[:300]})
            outcomes["UNEXPECTED_EXCEPTION"] += 1
    return {
        "campaign": "S3_COMPACT_V8",
        "experiment": "bounded_deterministic_native_lz_malformed_packet_fuzz",
        "status": "PASS" if not unexpected else "FAIL",
        "seed": args.seed,
        "cases": args.cases,
        "maximum_payload_bytes": args.max_packet_bytes,
        "maximum_expected_output_bytes": args.max_packet_bytes,
        "total_payload_bytes": total_payload_bytes,
        "memory_limit_bytes": memory_bytes,
        "instruction_budget": NATIVE_INSTRUCTION_BUDGET,
        "host": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(), "python": sys.version},
        "elapsed_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu_started,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "outcomes": dict(sorted(outcomes.items())),
        "unexpected": unexpected[:20],
        "scope": "actual S3 native LZ decoder through the C bridge; one loaded artifact and its 50-billion budget are shared by all calls",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0x56385638)
    parser.add_argument("--cases", type=int, default=4096)
    parser.add_argument("--max-packet-bytes", type=int, default=128)
    parser.add_argument("--memory-mib", type=int, default=1024)
    parser.add_argument("--output", default="benchmarks/s3-compact-v8/results_native_lz_fuzz.json")
    args = parser.parse_args()
    report = run(args)
    Path(args.output).resolve().write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "cases": report["cases"], "outcomes": report["outcomes"], "output": str(Path(args.output).resolve())}, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
