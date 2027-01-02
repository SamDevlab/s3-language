"""S3 V8: compile-time disk/L3 cache correctness, invalidation, and tamper tests."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

from bootstrap.s3 import OptimizationLevel, compile_source
from bootstrap.s3.backends.x86_64 import NativeToolchain
from bootstrap.s3.ffi import build_shared_library
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.optimizer import optimize_ir
from bootstrap.s3.predictive_native_lowering import (
    PredictiveLoweringCache,
    apply_predictive_native_lowering,
)
from bootstrap.s3.predictive_proof_checker import PredictiveVerificationCache

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

SAMPLE_SOURCE = """\
export fn sum_i2(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + i * i
        i = i + 1
    return acc

fn main() -> i64:
    return sum_i2(10)
"""


def test_predictive_lowering_disk_cache_persists_across_processes_and_detects_tamper(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / "pred_disk_cache"
    child_script = tmp_path / "run_pred_child.py"
    child_script.write_text(
        f"""\
import json, pathlib, sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from bootstrap.s3 import OptimizationLevel, compile_source
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.predictive_native_lowering import (
    PredictiveLoweringCache,
    apply_predictive_native_lowering,
)
from bootstrap.s3.predictive_proof_checker import PredictiveVerificationCache

src = {SAMPLE_SOURCE!r}
base = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
pcache = PredictiveLoweringCache(disk_dir=pathlib.Path(sys.argv[1]))
res = apply_predictive_native_lowering(
    base.ir,
    source_text=src,
    cache=pcache,
    verification_cache=PredictiveVerificationCache(),
    small_t_cutoff=int(sys.argv[2]),
)
val = execute_ir(res.module, entry="sum_i2", arguments=[17])
print(json.dumps({{"stats": pcache.stats(), "lowered": list(res.lowered_functions), "val": val}}))
""",
        encoding="utf-8",
    )

    p1 = subprocess.run(
        [sys.executable, str(child_script), str(cache_dir), "0"],
        capture_output=True,
        text=True,
        check=True,
    )
    out1 = json.loads(p1.stdout.strip().splitlines()[-1])
    assert out1["stats"]["misses"] >= 1
    assert out1["stats"]["stores"] >= 1
    assert "sum_i2" in out1["lowered"]
    assert out1["val"] == 1496

    # Process 2 with same source & flags must hit on disk without recomputing.
    p2 = subprocess.run(
        [sys.executable, str(child_script), str(cache_dir), "0"],
        capture_output=True,
        text=True,
        check=True,
    )
    out2 = json.loads(p2.stdout.strip().splitlines()[-1])
    assert out2["stats"]["hits"] >= 1
    assert out2["stats"]["stores"] == 0
    assert out2["lowered"] == out1["lowered"]
    assert out2["val"] == 1496

    # Changing small_t_cutoff must miss & re-store under distinct key.
    p3 = subprocess.run(
        [sys.executable, str(child_script), str(cache_dir), "64"],
        capture_output=True,
        text=True,
        check=True,
    )
    out3 = json.loads(p3.stdout.strip().splitlines()[-1])
    assert out3["stats"]["misses"] >= 1
    assert out3["stats"]["stores"] >= 1
    assert out3["val"] == 1496

    # Corrupting cached envelopes on disk must fail closed cleanly and recompute.
    json_files = sorted(cache_dir.glob("*.json"))
    assert json_files
    for jf in json_files:
        corrupted = json.loads(jf.read_text(encoding="utf-8"))
        corrupted["payload_sha256"] = "0" * 64
        jf.write_text(json.dumps(corrupted), encoding="utf-8")

    p4 = subprocess.run(
        [sys.executable, str(child_script), str(cache_dir), "0"],
        capture_output=True,
        text=True,
        check=True,
    )
    out4 = json.loads(p4.stdout.strip().splitlines()[-1])
    assert out4["stats"]["corruptions"] >= 1
    assert out4["val"] == 1496


def test_ffi_l3_disk_cache_hits_across_processes_and_respects_flags(
    tmp_path: pathlib.Path,
) -> None:
    if NativeToolchain.detect() is None:
        pytest.skip("native toolchain unavailable")
    ffi_cache_dir = tmp_path / "ffi_cache"
    child = tmp_path / "build_ffi_child.py"
    child.write_text(
        f"""\
import os, pathlib, sys
sys.path.insert(0, {str(REPO_ROOT)!r})
os.environ["S3_NATIVE_CACHE_DIR"] = sys.argv[1]
from bootstrap.s3 import OptimizationLevel
from bootstrap.s3.ffi import build_shared_library

out = build_shared_library(
    {SAMPLE_SOURCE!r},
    pathlib.Path(sys.argv[2]),
    optimization=OptimizationLevel.O1,
    predictive_exact=(sys.argv[3] == "1"),
    instruction_budget_mode=sys.argv[4],
    selective_hp_cost_model=True,
)
print(out.stat().st_size)
""",
        encoding="utf-8",
    )

    so1 = tmp_path / "a.so"
    so2 = tmp_path / "b.so"
    so3 = tmp_path / "c.so"
    subprocess.run([sys.executable, str(child), str(ffi_cache_dir), str(so1), "1", "exact-segment"], check=True)
    # Count cache entries before and after identical cross-process invocation.
    entries_after_1 = len(list(ffi_cache_dir.rglob("*")))
    subprocess.run([sys.executable, str(child), str(ffi_cache_dir), str(so2), "1", "exact-segment"], check=True)
    entries_after_2 = len(list(ffi_cache_dir.rglob("*")))
    assert entries_after_2 == entries_after_1
    assert so2.read_bytes() == so1.read_bytes()

    # Different budget mode must produce a distinct artifact and not reuse exact-segment.
    subprocess.run([sys.executable, str(child), str(ffi_cache_dir), str(so3), "1", "loop-hybrid"], check=True)
    assert so3.read_bytes() != so1.read_bytes()
