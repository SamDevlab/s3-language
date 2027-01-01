"""Render the summary tables of a campaign.json (see campaign.py) as Markdown."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ORDER = ["s3_match", "s3_mul", "c_o2", "c_o3", "numpy", "python", "wasm_s3_match", "wasm_s3_mul", "js"]


def fmt_ms(value: float) -> str:
    return f"{value:,.3f}" if value < 10 else f"{value:,.1f}"


def main() -> int:
    path = Path(sys.argv[1])
    raw = path.read_bytes()
    data = json.loads(raw)
    lines = [
        f"Raw file `campaign.json`, SHA-256 `{hashlib.sha256(raw).hexdigest()}` (kept outside Git).",
        "",
        f"- Commit `{data['commit']}`, {data['started_at_utc']}",
        f"- {data['cpu']}; {data['platform']}",
        f"- Python {data['python']}, NumPy {data['numpy']}, {data['gcc']}, Node {data.get('node', '?')}",
        f"- Artifact bytes: " + ", ".join(f"{k} {v:,}" for k, v in data["artifact_bytes"].items()),
        "",
        "Edge cases (all must be true): "
        + "; ".join(
            f"{name}: {'all exact' if all(v for v in checks.values()) else 'MISMATCH ' + str([k for k, v in checks.items() if not v])}"
            for name, checks in data["edge_cases"].items()
        ),
        "",
    ]
    for label, entry in data["sizes"].items():
        lines += [f"### {label}", "", "| implementation | exact | median ms | IQR ms |", "|---|---|---:|---:|"]
        summary = entry["summary"]
        for impl in [i for i in ORDER if i in summary]:
            s = summary[impl]
            exact = "reference" if impl == "python" else ("yes" if entry["parity"].get(impl) else "NO")
            lines.append(
                f"| `{impl}` | {exact} | {fmt_ms(s['median_ms'])} | "
                f"{fmt_ms(s['q1_ms'])}–{fmt_ms(s['q3_ms'])} |"
            )
        lines += ["", "| S3 vs baseline | baseline median ms | S3 median ms | baseline / S3 | 95% CI | verdict |", "|---|---:|---:|---:|---|---|"]
        for key, comp in entry["comparisons"].items():
            if "ratio_ref_over_s3" not in comp:
                lines.append(f"| `{key}` | | | | | {comp['verdict']} |")
                continue
            low, high = comp["ci95"]
            # CRITERIO.md calls the middle band "empate dentro de 5%"; a wide
            # interval there is undecided rather than a tie, so say that.
            if comp["verdict"] == "tie within 5%" and (low < 0.95 or high > 1.05):
                comp = {**comp, "verdict": "undecided (interval crosses the 5% band)"}
            lines.append(
                f"| `{key}` | {fmt_ms(comp['baseline_median_ms'])} | {fmt_ms(comp['s3_median_ms'])} | "
                f"{comp['ratio_ref_over_s3']:.2f}× | {low:.2f}–{high:.2f} | {comp['verdict']} |"
            )
        lines.append("")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
