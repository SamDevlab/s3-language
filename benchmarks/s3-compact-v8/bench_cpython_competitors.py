"""One-pass same-session CPython directory compression comparisons.

zstd, Brotli, and LZ4 compress the same deterministic tar stream; ZIP and 7-Zip
archive the source tree directly. The report keeps tar creation time separate
so the format difference is explicit rather than hidden.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time
from typing import Any

import resource
import sys


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "benchmarks" / "s3-compact-v4" / "corpus-data" / "files" / "projects" / "cpython-3.12.3"
S3_RESULT = ROOT / "benchmarks" / "s3-compact-v8" / "results_cpython_pack_test_extract.json"


def inventory(root: Path) -> dict[str, Any]:
    rows = []
    total = 0
    tree = hashlib.sha256()
    for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        digest = hashlib.sha256(path.read_bytes()).digest()
        size = path.stat().st_size
        encoded = relative.encode("utf-8")
        tree.update(len(encoded).to_bytes(4, "little"))
        tree.update(encoded)
        tree.update(size.to_bytes(8, "little"))
        tree.update(digest)
        rows.append({"path": relative, "size_bytes": size, "sha256": digest.hex()})
        total += size
    return {"file_count": len(rows), "raw_bytes": total, "tree_sha256": tree.hexdigest(), "files": rows}


def timed(command: list[str], *, cwd: Path | None = None) -> dict[str, Any]:
    wrapper = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--measure", json.dumps(command), "--cwd", str(cwd or "")],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        result = json.loads(wrapper.stdout)
    except json.JSONDecodeError as error:
        return {"status": "FAIL", "returncode": wrapper.returncode, "error": str(error), "stderr_tail": wrapper.stderr[-3000:]}
    return result


def measure_child(command: list[str], cwd: str) -> int:
    started = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=cwd or None,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - started
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(json.dumps({
        "status": "PASS" if process.returncode == 0 else "FAIL",
        "returncode": process.returncode,
        "wall_seconds": elapsed,
        "cpu_user_seconds": usage.ru_utime,
        "cpu_system_seconds": usage.ru_stime,
        "peak_rss_bytes": usage.ru_maxrss * 1024,
        "stderr_tail": process.stderr[-3000:] if process.returncode else "",
        "stdout_tail": process.stdout[-1000:] if process.returncode else "",
    }, sort_keys=True), flush=True)
    return 0


def extract_child(tool: str, archive: Path, destination: Path, expected_tree: str) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if tool in {"zstd", "brotli", "lz4"}:
        decoder = {
            "zstd": ["zstd", "-q", "-d", "-c", str(archive)],
            "brotli": ["brotli", "-d", "-c", str(archive)],
            "lz4": ["lz4", "-q", "-d", "-c", str(archive)],
        }[tool]
        with subprocess.Popen(decoder, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as decompressor:
            assert decompressor.stdout is not None
            with subprocess.Popen(["tar", "-xf", "-", "-C", str(destination)], stdin=decompressor.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as extractor:
                decompressor.stdout.close()
                extract_stdout, extract_stderr = extractor.communicate()
            decode_returncode = decompressor.wait()
            returncodes = [decompressor.returncode, extractor.returncode]
            returncodes[0] = decode_returncode
            stderr = (extract_stderr or b"").decode("utf-8", errors="replace")
            stdout = (extract_stdout or b"").decode("utf-8", errors="replace")
    elif tool == "zip":
        process = subprocess.run(["unzip", "-q", str(archive), "-d", str(destination)], capture_output=True, text=True, check=False)
        returncodes = [process.returncode]
        stderr, stdout = process.stderr, process.stdout
    else:
        process = subprocess.run(["7z", "x", "-bd", "-y", f"-o{destination}", str(archive)], capture_output=True, text=True, check=False)
        returncodes = [process.returncode]
        stderr, stdout = process.stderr, process.stdout
    elapsed = time.perf_counter() - started
    hash_started = time.perf_counter()
    actual = inventory(destination)["tree_sha256"]
    hash_elapsed = time.perf_counter() - hash_started
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(json.dumps({
        "status": "PASS" if all(code == 0 for code in returncodes) and actual == expected_tree else "FAIL",
        "returncodes": returncodes,
        "wall_seconds": elapsed,
        "tree_hash_seconds": hash_elapsed,
        "cpu_user_seconds": usage.ru_utime,
        "cpu_system_seconds": usage.ru_stime,
        "peak_rss_bytes": usage.ru_maxrss * 1024,
        "tree_sha256": actual,
        "tree_matches_source": actual == expected_tree,
        "stderr_tail": stderr[-3000:] if any(code != 0 for code in returncodes) else "",
        "stdout_tail": stdout[-1000:] if any(code != 0 for code in returncodes) else "",
    }, sort_keys=True), flush=True)
    return 0


def timed_extract(tool: str, archive: Path, destination: Path, expected_tree: str) -> dict[str, Any]:
    wrapper = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--extract-child", tool, str(archive), str(destination), expected_tree],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return json.loads(wrapper.stdout)
    except json.JSONDecodeError as error:
        return {"status": "FAIL", "returncode": wrapper.returncode, "error": str(error), "stderr_tail": wrapper.stderr[-3000:]}


def version(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return (result.stdout + result.stderr).strip().splitlines()[0][:300] if result.returncode == 0 else f"unavailable exit={result.returncode}"


def run(args: argparse.Namespace) -> dict[str, Any]:
    source = Path(args.source).resolve(strict=True)
    input_data = inventory(source)
    if input_data["file_count"] != 951 or input_data["raw_bytes"] != 21_557_119:
        raise ValueError("pinned CPython subset differs from 951 files / 21,557,119 bytes")
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    s3 = json.loads(S3_RESULT.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="s3c-v8-competitors-") as temp_name:
        temp = Path(temp_name)
        tar_path = temp / "cpython-3.12.3.tar"
        tar_result = timed([
            "tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner",
            "-cf", str(tar_path), "-C", str(source), ".",
        ])
        if tar_result["status"] != "PASS":
            raise RuntimeError(f"deterministic tar preparation failed: {tar_result}")
        tar_result["archive_bytes"] = tar_path.stat().st_size
        scenarios = [
            ("zstd-3-tar", "zstd", ["zstd", "-q", "-f", "-T1", "-3", str(tar_path), "-o", str(temp / "cpython.tar.zst")]),
            ("brotli-q5-tar", "brotli", ["brotli", "-q", "5", "-f", "-o", str(temp / "cpython.tar.br"), str(tar_path)]),
            ("lz4-1-tar", "lz4", ["lz4", "-q", "-f", "-1", str(tar_path), str(temp / "cpython.tar.lz4")]),
            ("zip-6", "zip", ["zip", "-X", "-6", "-q", "-r", str(temp / "cpython.zip"), "."]),
            ("7zip-lzma2-5", "7z", ["7z", "a", "-t7z", "-m0=lzma2", "-mx=5", "-mmt=1", "-bd", "-y", str(temp / "cpython.7z"), "."]),
        ]
        archive_candidates = {
            "zstd": temp / "cpython.tar.zst",
            "brotli": temp / "cpython.tar.br",
            "lz4": temp / "cpython.tar.lz4",
            "zip": temp / "cpython.zip",
            "7z": temp / "cpython.7z",
        }
        verify_commands = {
            "zstd": ["zstd", "-q", "-t", str(archive_candidates["zstd"])],
            "brotli": ["brotli", "-t", str(archive_candidates["brotli"])],
            "lz4": ["lz4", "-q", "-t", str(archive_candidates["lz4"])],
            "zip": ["unzip", "-tq", str(archive_candidates["zip"])],
            "7z": ["7z", "t", "-bd", str(archive_candidates["7z"])],
        }
        rows = []
        versions = {
            "zstd": version(["zstd", "--version"]),
            "brotli": version(["brotli", "--version"]),
            "lz4": version(["lz4", "--version"]),
            "zip": version(["zip", "-v"]),
            "7z": version(["7z", "i"]),
            "tar": version(["tar", "--version"]),
        }
        for label, tool, command in scenarios:
            measure = timed(command, cwd=source if tool in {"zip", "7z"} else None)
            archive = archive_candidates[tool]
            measure.update({
                "label": label,
                "tool": tool,
                "archive_bytes": archive.stat().st_size if archive.is_file() else None,
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest() if archive.is_file() else None,
            })
            if tool in {"zstd", "brotli", "lz4"}:
                measure["total_pack_wall_seconds_including_tar"] = (
                    tar_result["wall_seconds"] + measure["wall_seconds"]
                )
                measure["total_pack_cpu_seconds_including_tar"] = (
                    tar_result["cpu_user_seconds"] + tar_result["cpu_system_seconds"]
                    + measure["cpu_user_seconds"] + measure["cpu_system_seconds"]
                )
            if measure["archive_bytes"] is not None:
                measure["ratio_vs_raw_input"] = measure["archive_bytes"] / input_data["raw_bytes"]
                throughput_wall = measure.get("total_pack_wall_seconds_including_tar", measure["wall_seconds"])
                measure["raw_mib_per_second"] = input_data["raw_bytes"] / max(0.001, throughput_wall) / (1024 * 1024)
                measure["verification"] = timed(verify_commands[tool])
                destination = temp / f"extract-{tool}"
                measure["extraction"] = timed_extract(tool, archive, destination, input_data["tree_sha256"])
                measure["tree_matches_source"] = measure["extraction"].get("tree_matches_source") is True
            rows.append(measure)

        s3_rows = []
        for scenario in s3["scenarios"]:
            pack = scenario["pack"]["result"]
            s3_rows.append({
                "label": scenario["label"],
                "archive_bytes": pack["archive_bytes"],
                "archive_sha256": pack["archive_sha256"],
                "ratio_vs_raw_input": pack["ratio"],
                "pack_wall_seconds": pack["wall_seconds"],
                "pack_cpu_seconds": pack["cpu_seconds"],
                "pack_peak_rss_bytes": pack["peak_rss_bytes"],
                "test_wall_seconds": scenario["test"]["result"]["wall_seconds"],
                "extract_wall_seconds": scenario["extract"]["result"]["wall_seconds"],
                "tree_sha256": scenario["extract"]["result"]["tree_sha256"],
            })
        return {
            "campaign": "S3_COMPACT_V8",
            "experiment": "cpython_same_session_external_compressors",
            "status": "COMPLETE" if all(
                row["status"] == "PASS" and row.get("verification", {}).get("status") == "PASS" and row.get("extraction", {}).get("status") == "PASS"
                for row in rows
            ) else "PARTIAL",
            "source": {
                "file_count": input_data["file_count"],
                "raw_bytes": input_data["raw_bytes"],
                "tree_sha256": input_data["tree_sha256"],
                "license": "PSF-2.0",
            },
            "method": {
                "runs": 1,
                "filesystem": "WSL /mnt/c mounted Windows filesystem for source; outputs in WSL /tmp",
                "stream_codecs_input": "one deterministic GNU tar stream with sorted paths, epoch mtimes, numeric owner 0/group 0",
                "stream_codecs_timing": "tar creation timed separately; compressor timing excludes tar preparation and reflects one compressor process",
                "zip_7zip_input": "same source directory compressed directly; these formats include their own path metadata",
                "quality_settings": {"zstd": "-3 -T1", "brotli": "-q 5", "lz4": "-1", "zip": "-6, -X", "7z": "LZMA2 -mx=5 -mmt=1"},
                "timing_tool": "single-operation Python wrapper using resource.RUSAGE_CHILDREN user/system CPU and maximum child RSS",
            },
            "tool_versions": versions,
            "tar_preparation": tar_result,
            "competitors": rows,
            "s3solid_same_session": s3_rows,
            "limitations": [
                "Single run per competitor; use as a same-session reference, not a statistically stable ranking.",
                "tar-based codecs include tar headers in archive size; tar preparation is reported separately from compressor time.",
                "ZIP/7-Zip directory metadata differs from S3SOLID metadata, so ratios are informative rather than format-identical.",
            ],
        }


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--measure":
        return measure_child(json.loads(sys.argv[2]), sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--cwd" else "")
    if len(sys.argv) > 1 and sys.argv[1] == "--extract-child":
        return extract_child(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--output", default="benchmarks/s3-compact-v8/results_cpython_competitors.json")
    args = parser.parse_args()
    result = run(args)
    Path(args.output).resolve().write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "output": str(Path(args.output).resolve()),
        "competitors": [{"label": row["label"], "status": row["status"], "archive_bytes": row["archive_bytes"]} for row in result["competitors"]],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
