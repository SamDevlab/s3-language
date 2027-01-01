#!/usr/bin/env python3
"""S3_GPU_BUFFER_INTEGRITY_V4_2: Boundary (16k..1M), D2D copy, bit-patterns, and canary sentinels."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import wgpu

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labs.gpu import GpuRuntime  # noqa: E402


CANARY_U32 = np.uint32(0xDEADBEEF)
CANARY_LEN = 16


def _check_with_canary(rt: GpuRuntime, payload_u32: np.ndarray, *, do_d2d: bool) -> dict[str, Any]:
    n = len(payload_u32)
    padded = np.empty(n + 2 * CANARY_LEN, dtype=np.uint32)
    padded[:CANARY_LEN] = CANARY_U32
    padded[CANARY_LEN : CANARY_LEN + n] = payload_u32
    padded[CANARY_LEN + n :] = CANARY_U32

    src = rt.device.create_buffer(
        size=padded.nbytes,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC,
    )
    rt.device.queue.write_buffer(src, 0, padded)

    if do_d2d:
        dst = rt.device.create_buffer(
            size=padded.nbytes,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC,
        )
        enc = rt.device.create_command_encoder()
        enc.copy_buffer_to_buffer(src, 0, dst, 0, padded.nbytes)
        rt.device.queue.submit([enc.finish()])
        rt.device.queue.on_submitted_work_done_sync()
        out_raw = np.frombuffer(rt.device.queue.read_buffer(dst), dtype=np.uint32).copy()
        dst.destroy()
    else:
        rt.device.queue.on_submitted_work_done_sync()
        out_raw = np.frombuffer(rt.device.queue.read_buffer(src), dtype=np.uint32).copy()

    src.destroy()
    head_ok = bool(np.all(out_raw[:CANARY_LEN] == CANARY_U32))
    tail_ok = bool(np.all(out_raw[CANARY_LEN + n :] == CANARY_U32))
    body = out_raw[CANARY_LEN : CANARY_LEN + n]
    bad = np.where(body != payload_u32)[0]
    first_idx = int(bad[0]) if len(bad) > 0 else None
    return {
        "n_elements": n,
        "bytes": int(payload_u32.nbytes),
        "canary_head_ok": head_ok,
        "canary_tail_ok": tail_ok,
        "mismatch_count": int(len(bad)),
        "first_idx": first_idx,
        "first_idx_mod4": (first_idx % 4) if first_idx is not None else None,
        "xor_hex": f"0x{int(body[first_idx] ^ payload_u32[first_idx]):08x}" if first_idx is not None else None,
    }


def main() -> int:
    sizes = [16384, 32768, 65535, 65536, 65537, 131072, 262144, 524288, 1048576]
    rng = np.random.default_rng(42)
    results: dict[str, Any] = {"sizes": sizes, "backends": {}}

    for backend in ("Vulkan", "D3D12"):
        rt = GpuRuntime(require_physical=True, preferred_backend=backend)
        rows = []
        for n in sizes:
            patterns = {
                "zeros": np.zeros(n, dtype=np.uint32),
                "alt_55_aa": np.tile(np.array([0x55555555, 0xAAAAAAAA], dtype=np.uint32), (n + 1) // 2)[:n],
                "inc_u32": np.arange(n, dtype=np.uint32),
                "prng_u32": rng.integers(0, 0xFFFFFFFF, size=n, dtype=np.uint32),
            }
            entry: dict[str, Any] = {"n": n}
            for pname, parr in patterns.items():
                r_rt = _check_with_canary(rt, parr, do_d2d=False)
                r_d2d = _check_with_canary(rt, parr, do_d2d=True)
                entry[f"{pname}_rt_bad"] = r_rt["mismatch_count"]
                entry[f"{pname}_d2d_bad"] = r_d2d["mismatch_count"]
                if r_rt["mismatch_count"] or r_d2d["mismatch_count"]:
                    entry[f"{pname}_mod4"] = r_d2d["first_idx_mod4"] if r_d2d["mismatch_count"] else r_rt["first_idx_mod4"]
            rows.append(entry)
            print(
                f"[{backend}] n={n:7d} | zeros(rt={entry['zeros_rt_bad']},d2d={entry['zeros_d2d_bad']}) "
                f"alt(rt={entry['alt_55_aa_rt_bad']},d2d={entry['alt_55_aa_d2d_bad']}) "
                f"inc(rt={entry['inc_u32_rt_bad']},d2d={entry['inc_u32_d2d_bad']}) "
                f"prng(rt={entry['prng_u32_rt_bad']},d2d={entry['prng_u32_d2d_bad']})",
                flush=True,
            )
        results["backends"][backend] = rows

    out_path = ROOT / "gpu_integrity_v4_2_report.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

