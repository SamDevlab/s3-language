"""Inventory candidate legacy/closed-world S3 test assertions (no mutations).

This static scanner is a review aid, NOT a test-pass verdict. Results may include
intentional ABI / golden / security contracts which must remain strict.
Run: python tools/s3_contract_audit.py [--json] [--output path]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

PATTERNS = {
    "closed_opcode_catalog": re.compile(
        r"set\((?:IR|Assembly)Opcode\)|__members__|len\(builtin_names\)"
    ),
    "api_or_pass_shape": re.compile(
        r"signature\(|tuple\(parameters\)|fields\(|__all__|_o1_passes\("
    ),
    "golden_or_checksum": re.compile(
        r"sha256|\.read_bytes\(|golden|\.assembly\.render\("
    ),
    "exact_resource_count": re.compile(
        r"assert\s+(?:len\([^\n]+?\)|[\w.]+(?:_size|_count|_bytes|_instructions|_blocks|_registers))\s*==\s*\d+"
    ),
    "physical_register_expectation": re.compile(
        r"assert.*?(?:mov |add |imul |sub |cmp |jo |\[rbp|\[rsp)"
    ),
}


def inventory(root: Path) -> tuple[int, list[dict[str, str | int]]]:
    files = sorted((root / "tests").glob("test_*.py"))
    matches: list[dict[str, str | int]] = []
    for file in files:
        text = file.read_text(encoding="utf-8-sig", errors="replace")
        for line_number, line in enumerate(text.splitlines(), 1):
            for category, pattern in PATTERNS.items():
                if pattern.search(line):
                    matches.append(
                        {
                            "category": category,
                            "file": file.relative_to(root).as_posix(),
                            "line": line_number,
                            "statement": line.strip()[:240],
                        }
                    )
    return len(files), matches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json", action="store_true", help="write the complete candidate inventory as JSON")
    parser.add_argument("--output", type=Path, help="optional output file (otherwise stdout)")
    args = parser.parse_args()

    file_count, matches = inventory(args.root.resolve())
    by_category = Counter(item["category"] for item in matches)
    if args.json:
        report = json.dumps(
            {"test_modules": file_count, "review_candidates": len(matches), "categories": dict(by_category), "matches": matches},
            indent=2, ensure_ascii=False,
        )
    else:
        lines = [f"S3 contract review: {file_count} test modules; {len(matches)} heuristic matches"]
        for category in PATTERNS:
            subset = [match for match in matches if match["category"] == category]
            lines.append(f"  {category}: {len(subset)} occurrences in {len({item['file'] for item in subset})} files")
            files = Counter(str(match["file"]) for match in subset)
            lines.extend(f"    {count:3}  {name}" for name, count in files.most_common(10))
        lines.append("CAUTION: findings are candidates, not evidence of broken contracts.")
        report = "\n".join(lines)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
