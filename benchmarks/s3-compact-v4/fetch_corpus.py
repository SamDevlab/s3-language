"""Fetch and prepare a pinned, license-documented, non-private V4 corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import time
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
DATA = BENCH / "corpus-data"
FILES = DATA / "files"
DOWNLOADS = DATA / "downloads"
MAX_DOWNLOAD_BYTES = 30 * 1024 * 1024
MAX_EXTRACTED_BYTES = 128 * 1024 * 1024
MAX_PROJECT_FILES = 15000
EXPECTED_SOURCE_SHA256 = {
    "cpython-3.12.3": "56bfef1fdfc1221ce6720e43a661e3eb41785dd914ce99698d8c7896af4bdaa1",
    "uci-wine-quality": "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4",
    "census-apportionment-history": "d9be9c833ad936ee309a83fa6428a3ae2f82d5d8e5b2c69c4d6ff1e79ba57fcd",
    "nasa-big-blue-marble": "c1997376c3739f093b6fda6c438ddf2776695e1829d9413627aff94a7ea46d47",
    "cc0-synthetic-bell": "b683707a6ca9f2ecabf7644611eb7b7ac122da078e83bbb490267dbfb7d50024",
    "nasa-bennu-video": "8ab9d3ffa652da954a58ba8e8e055ced5b8e7ae501bb79b919a41245b962fe7a",
}

SOURCE_INFO = {
    "cpython-3.12.3": {
        "url": "https://www.python.org/ftp/python/3.12.3/Python-3.12.3.tar.xz",
        "license": "PSF-2.0 for core sources and documentation; top-level license notices retained",
        "license_url": "https://docs.python.org/3.12/license.html",
        "attribution": "Python Software Foundation; CPython 3.12.3 source release",
        "categories": ["source-code", "documentation", "many-small-files"],
    },
    "uci-wine-quality": {
        "url": "https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
        "license": "CC-BY-4.0",
        "license_url": "https://archive.ics.uci.edu/contribute/donation",
        "attribution": "P. Cortez, A. Cerdeira, F. Almeida, T. Matos, and J. Reis, 2009, DOI 10.24432/C56S3T",
        "categories": ["csv", "derived-jsonl", "derived-sql", "many-small-files"],
    },
    "census-apportionment-history": {
        "url": "https://www2.census.gov/programs-surveys/decennial/2020/data/apportionment/apportionment.csv",
        "license": "U.S. federal government statistical data; aggregated state population totals",
        "license_url": "https://www.census.gov/data/developers/about/terms-of-service.html",
        "attribution": "U.S. Census Bureau, Historical Apportionment Data (1910-2020)",
        "categories": ["csv"],
    },
    "nasa-big-blue-marble": {
        "url": "https://upload.wikimedia.org/wikipedia/commons/7/7a/Big_Blue_Marble_-_GPN-2002-000112.jpg",
        "license": "Public domain in the United States because created by NASA; jurisdiction-specific",
        "license_url": "https://commons.wikimedia.org/wiki/File:Big_Blue_Marble_-_GPN-2002-000112.jpg",
        "attribution": "NASA / GOES-8, GPN-2002-000112",
        "categories": ["already-compressed-image"],
    },
    "nasa-bennu-video": {
        "url": "https://images-assets.nasa.gov/video/GSFC_20140923_Bennu_m11661_Teaser/GSFC_20140923_Bennu_m11661_Teaser~mobile.mp4",
        "license": "NASA-created U.S. government media; follow NASA media usage guidelines and asset-level restrictions",
        "license_url": "https://www.nasa.gov/nasa-brand-center/images-and-media/",
        "attribution": "NASA Goddard Space Flight Center; Walt Feimer, Michael Lentz, Rich Melnick, Michael Starobin; Dan Gallagher; Bennu's Journey Teaser (2014-09-23)",
        "asset_url": "https://images.nasa.gov/details/GSFC_20140923_Bennu_m11661_Teaser",
        "categories": ["already-compressed-video"],
    },
    "cc0-synthetic-bell": {
        "url": "https://upload.wikimedia.org/wikipedia/commons/4/4f/Synthetic_bell_sound.ogg",
        "license": "CC0-1.0",
        "license_url": "https://commons.wikimedia.org/wiki/File:Synthetic_bell_sound.ogg",
        "attribution": "Achim55, Synthetic bell sound.ogg (synthetically generated)",
        "categories": ["already-compressed-audio"],
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(
    url: str,
    destination: Path,
    *,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    expected_sha256: str | None = None,
) -> dict[str, object]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "S3-Compact-V4-corpus/1.0"})
    total = 0
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            final_url = response.geturl()
            if not final_url.startswith("https://"):
                raise ValueError(f"refusing non-HTTPS final URL: {final_url}")
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > max_bytes:
                    raise ValueError(f"download exceeds {max_bytes} byte limit: {url}")
                digest.update(block)
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        actual_sha256 = digest.hexdigest()
        if expected_sha256 is not None and actual_sha256 != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual_sha256}")
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    os.replace(temporary, destination)
    return {
        "requested_url": url,
        "final_url": final_url,
        "size_bytes": total,
        "sha256": actual_sha256,
    }


def safe_member(name: str) -> PurePosixPath | None:
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        return None
    if "\\" in name or "\x00" in name:
        return None
    return path


def prepare_cpython(archive_path: Path) -> tuple[int, int]:
    destination = FILES / "projects" / "cpython-3.12.3"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    allowed_roots = {"Doc", "Include", "Objects", "Parser", "Programs", "Python"}
    extensions = {".c", ".h", ".py", ".rst", ".md", ".txt", ".json"}
    file_count = 0
    total_bytes = 0
    with tarfile.open(archive_path, mode="r:xz") as source:
        for member in source:
            safe = safe_member(member.name)
            if safe is None or not member.isfile() or member.issym() or member.islnk():
                continue
            parts = safe.parts
            if not parts or not parts[0].startswith("Python-3.12.3"):
                continue
            relative = PurePosixPath(*parts[1:])
            if not relative.parts:
                continue
            if relative.as_posix() == "LICENSE":
                pass
            elif relative.parts[0] not in allowed_roots or relative.suffix.lower() not in extensions:
                continue
            if file_count >= MAX_PROJECT_FILES or total_bytes + member.size > MAX_EXTRACTED_BYTES:
                raise ValueError("CPython source subset exceeds the configured extraction limit")
            source_stream = source.extractfile(member)
            if source_stream is None:
                continue
            output_path = destination.joinpath(*relative.parts)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("xb") as output:
                shutil.copyfileobj(source_stream, output, 1024 * 1024)
            file_count += 1
            total_bytes += member.size
    return file_count, total_bytes


def prepare_uci(zip_path: Path) -> list[Path]:
    destination = FILES / "data"
    destination.mkdir(parents=True, exist_ok=True)
    result = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in ("winequality-white.csv", "winequality-red.csv", "winequality.names"):
            info = archive.getinfo(name)
            if info.file_size > 5 * 1024 * 1024:
                raise ValueError(f"unexpected UCI file size: {name}")
            output = destination / name
            output.write_bytes(archive.read(name))
            result.append(output)
    return result


def derive_uci_formats(csv_path: Path) -> tuple[Path, Path]:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8", newline=""), delimiter=";"))
    jsonl_path = csv_path.with_suffix(".jsonl")
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    sql_path = csv_path.with_suffix(".sql")
    columns = list(rows[0])
    with sql_path.open("w", encoding="utf-8", newline="\n") as output:
        output.write("CREATE TABLE wine_quality (")
        output.write(", ".join(f'"{name}" TEXT' for name in columns))
        output.write(");\n")
        for row in rows:
            values = ", ".join("'" + value.replace("'", "''") + "'" for value in row.values())
            output.write("INSERT INTO wine_quality VALUES (" + values + ");\n")
    return jsonl_path, sql_path


def prepare_many_small_files(csv_paths: list[Path]) -> int:
    """Create a row-per-file layout from the licensed data, clearly labelled derived."""

    destination = FILES / "datasets" / "wine-quality-records"
    if destination.exists():
        shutil.rmtree(destination)
    file_count = 0
    for csv_path in sorted(csv_paths):
        if csv_path.suffix.lower() != ".csv":
            continue
        color = "white" if "white" in csv_path.name else "red"
        color_directory = destination / color
        color_directory.mkdir(parents=True)
        with csv_path.open(encoding="utf-8", newline="") as source:
            rows = csv.DictReader(source, delimiter=";")
            for index, row in enumerate(rows, 1):
                output = color_directory / f"{index:06d}.json"
                output.write_text(
                    json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                file_count += 1
    if file_count > MAX_PROJECT_FILES:
        raise ValueError("row-per-file UCI derivative exceeds the configured file count")
    return file_count


def copy_zstd_binary() -> Path:
    source = Path("/usr/bin/zstd")
    if not source.is_file():
        raise FileNotFoundError("the installed zstd executable is unavailable")
    output = FILES / "executables" / "zstd"
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, output)
    copyright_file = Path("/usr/share/doc/zstd/copyright")
    if copyright_file.is_file():
        shutil.copyfile(copyright_file, output.with_name("zstd-copyright"))
    version = subprocess.run(
        [str(source), "--version"], capture_output=True, text=True, timeout=5, check=True
    ).stdout.strip()
    return output


def prepare_synthetic_log() -> Path:
    output = FILES / "synthetic" / "benchmark-events.log"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for index in range(5000):
            elapsed_ms = (index * 7919) % 25000
            status = (200, 200, 200, 304, 404)[index % 5]
            stream.write(
                f"2026-11-08T12:{(index // 60) % 60:02d}:{index % 60:02d}Z "
                f"benchmark request={index:06d} status={status} elapsed_ms={elapsed_ms} "
                f"route=/s3c/v4/block/{index % 97:02d}\n"
            )
    return output


def build_manifest(
    *,
    cpython_info: tuple[int, int],
    zstd_path: Path,
    acquisitions: dict[str, dict[str, object]],
    small_file_count: int,
) -> dict[str, object]:
    entries = []
    for path in sorted(FILES.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(FILES).as_posix()
        if relative.startswith("projects/cpython-3.12.3/"):
            source_id = "cpython-3.12.3"
            kind = "core source/documentation tree; vendored modules and unsafe/unselected file kinds excluded"
        elif relative.startswith("datasets/wine-quality-records/"):
            source_id = "uci-wine-quality"
            kind = "derived row-per-JSON file layout from the original licensed CSVs"
        elif relative.endswith(".csv") or relative.endswith(".names"):
            source_id, kind = "uci-wine-quality", "original UCI dataset file"
        elif relative.endswith(".jsonl") or relative.endswith(".sql"):
            source_id, kind = "uci-wine-quality", "derived transformation from winequality-white.csv"
        elif relative.endswith("census-apportionment-history.csv"):
            source_id, kind = "census-apportionment-history", "original aggregated government CSV"
        elif relative.endswith(".jpg"):
            source_id, kind = "nasa-big-blue-marble", "original JPEG"
        elif relative.endswith(".ogg"):
            source_id, kind = "cc0-synthetic-bell", "original Ogg Vorbis audio"
        elif relative.endswith(".mp4"):
            source_id, kind = "nasa-bennu-video", "NASA source MP4 (mobile encode)"
        elif relative.endswith("/zstd") or relative == "executables/zstd":
            source_id, kind = "system-zstd-binary", "installed Debian package executable copied as an input sample"
        elif relative.endswith("zstd-copyright"):
            source_id, kind = "system-zstd-binary", "installed Debian package copyright and license notices"
        else:
            source_id, kind = "synthetic-fixture", "deterministically generated; not real-world log data"
        entries.append({
            "path": relative,
            "source_id": source_id,
            "kind": kind,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    total = sum(item["size_bytes"] for item in entries)
    return {
        "schema_version": "1.0.0",
        "campaign": "S3_COMPACT_V4",
        "retrieved_utc_epoch": int(time.time()),
        "total_file_bytes": total,
        "file_count": len(entries),
        "cpython_subset": {"file_count": cpython_info[0], "total_bytes": cpython_info[1]},
        "derived_small_file_dataset": {
            "file_count": small_file_count,
            "layout": "one compact JSON object per file, split by wine color",
        },
        "zstd_executable": {
            "path": "executables/zstd",
            "version": subprocess.run(
                [str(zstd_path), "--version"], capture_output=True, text=True, timeout=5, check=True
            ).stdout.strip(),
            "package": "Debian zstd 1.5.5+dfsg2-2build1.1",
            "license": "BSD-3-Clause or GPL-2; this benchmark selects the BSD-3-Clause option",
        },
        "acquisitions": acquisitions,
        "sources": SOURCE_INFO,
        "excluded": {
            "production_logs": "No real log source passed both license and privacy review. LogHub was excluded because it warns its datasets may not be sanitized. The included log fixture is synthetic and clearly labelled.",
            "sql_exports": "No native public SQL export was sourced; the .sql file is derived from UCI CSV and labelled as such.",
        },
        "files": entries,
    }


def build_public_source_manifest(manifest: dict[str, object]) -> dict[str, object]:
    acquisitions = manifest["acquisitions"]
    sources = []
    for source_id, source in sorted(SOURCE_INFO.items()):
        acquisition = acquisitions[source_id]
        sources.append({
            "source_id": source_id,
            **source,
            "download_sha256": acquisition["sha256"],
            "download_bytes": acquisition["size_bytes"],
        })
    zstd_binary = FILES / "executables" / "zstd"
    return {
        "schema_version": "1.0.0",
        "campaign": "S3_COMPACT_V4",
        "corpus_file_count": manifest["file_count"],
        "corpus_total_file_bytes": manifest["total_file_bytes"],
        "cpython_source_subset": manifest["cpython_subset"],
        "derived_small_file_dataset": manifest["derived_small_file_dataset"],
        "sources": sources,
        "local_tool_input": {
            "path": "executables/zstd",
            "size_bytes": zstd_binary.stat().st_size,
            "sha256": sha256_file(zstd_binary),
            **manifest["zstd_executable"],
        },
        "excluded": manifest["excluded"],
        "reproduction": "Run fetch_corpus.py from Linux/WSL with Python 3.11+; all source downloads are HTTPS, bounded, and checked against pinned SHA-256 digests.",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-total-bytes", type=int, default=MAX_EXTRACTED_BYTES)
    args = parser.parse_args()
    if not 1 <= args.max_total_bytes <= 256 * 1024 * 1024:
        parser.error("--max-total-bytes must be in [1, 268435456]")
    DATA.mkdir(parents=True, exist_ok=True)
    DOWNLOADS.mkdir(parents=True, exist_ok=True)

    cpython_archive = DOWNLOADS / "Python-3.12.3.tar.xz"
    acquisitions: dict[str, dict[str, object]] = {}
    acquisitions["cpython-3.12.3"] = fetch(
        SOURCE_INFO["cpython-3.12.3"]["url"], cpython_archive,
        max_bytes=25 * 1024 * 1024,
        expected_sha256=EXPECTED_SOURCE_SHA256["cpython-3.12.3"],
    )
    cpython_info = prepare_cpython(cpython_archive)

    uci_zip = DOWNLOADS / "wine-quality.zip"
    acquisitions["uci-wine-quality"] = fetch(
        SOURCE_INFO["uci-wine-quality"]["url"], uci_zip,
        max_bytes=5 * 1024 * 1024,
        expected_sha256=EXPECTED_SOURCE_SHA256["uci-wine-quality"],
    )
    csv_files = prepare_uci(uci_zip)
    derive_uci_formats(next(path for path in csv_files if path.name == "winequality-white.csv"))
    small_file_count = prepare_many_small_files(csv_files)

    census_url = SOURCE_INFO["census-apportionment-history"]["url"]
    census_path = FILES / "data" / "census-apportionment-history.csv"
    census_path.parent.mkdir(parents=True, exist_ok=True)
    acquisitions["census-apportionment-history"] = fetch(
        census_url,
        census_path,
        max_bytes=1024 * 1024,
        expected_sha256=EXPECTED_SOURCE_SHA256["census-apportionment-history"],
    )
    with census_path.open(encoding="utf-8", newline="") as census_file:
        census_rows = list(csv.DictReader(census_file))
    if len(census_rows) < 50 or not {"Name", "Geography Type", "Year", "Resident Population"}.issubset(census_rows[0]):
        raise ValueError("Census download returned an unexpected apportionment table")
    if not any(row.get("Year") == "2020" for row in census_rows):
        raise ValueError("Census download does not contain 2020 population totals")

    for source_id, filename, max_bytes in (
        ("nasa-big-blue-marble", "media/Big_Blue_Marble.jpg", 10 * 1024 * 1024),
        ("cc0-synthetic-bell", "media/Synthetic_bell_sound.ogg", 2 * 1024 * 1024),
        ("nasa-bennu-video", "media/Bennu_Journey_Teaser.mp4", 10 * 1024 * 1024),
    ):
        destination = FILES / filename
        acquisitions[source_id] = fetch(
            SOURCE_INFO[source_id]["url"],
            destination,
            max_bytes=max_bytes,
            expected_sha256=EXPECTED_SOURCE_SHA256[source_id],
        )

    zstd_path = copy_zstd_binary()
    prepare_synthetic_log()
    manifest = build_manifest(
        cpython_info=cpython_info,
        zstd_path=Path("/usr/bin/zstd"),
        acquisitions=acquisitions,
        small_file_count=small_file_count,
    )
    total_bytes = int(manifest["total_file_bytes"])
    if total_bytes > args.max_total_bytes:
        raise ValueError(f"prepared corpus is {total_bytes} bytes, above configured limit")
    manifest_path = DATA / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    public_manifest_path = BENCH / "corpus_sources.json"
    public_manifest_path.write_text(
        json.dumps(build_public_source_manifest(manifest), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"files: {manifest['file_count']}")
    print(f"corpus_bytes: {total_bytes}")
    print(f"manifest: {manifest_path}")
    print(f"source_manifest: {public_manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
