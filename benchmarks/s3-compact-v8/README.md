# S3 Compact V8 extraction profiling

`solid_archive.py` now accepts an optional `SolidExtractionProfile` on list,
test, and extract calls. The profile records cumulative seconds, call counts,
items, and bytes. Its `operation_total` is the wall time of the public call and
overlaps the component stages.

The profiler separates archive inspection, metadata reads and integrity,
index/page decoding, group identification, payload reads, decompression, group
SHA-256 or CRC-32, staged directory creation and writes, file SHA-256 updates
and finalization, destination preflight and promotion, workspace setup, and
workspace cleanup. RAW groups have no decompression stage. The profile is
opt-in; the default call signatures and return values remain compatible.

Extraction currently does not call `fsync`: buffered file close is included in
`staged_file_write`, and `os.replace` is measured under
`destination_promotion`. The profile reports both costs without adding a new
durability contract.

The extractor now updates V1/V2/V3 file SHA-256 while it writes already
verified group slices into staging. This removes a second read of each staged
file while preserving the check before promotion. It also creates staging
directories once per unique directory instead of checking the parent on every
group segment. Group SHA-256 / CRC-32 validation still completes before bytes
from that group are written to staging.

## Reproduce the synthetic filesystem workload

This fixture is synthetic and does not contain CPython source. It has 951
files and 21,557,119 raw bytes: 950 one KiB repeated-byte files plus a 20,584,319
byte repeated-pattern file that crosses many groups. The generator prints the
tree manifest SHA-256 and refuses to write into a non-empty output directory.

```sh
python3 benchmarks/s3-compact-v8/make_synthetic_extraction_fixture.py /tmp/s3c-v8-fixture
python3 benchmarks/s3-compact-v8/bench_extraction_profile.py \
  --source /tmp/s3c-v8-fixture \
  --output /tmp/s3c-v8-results \
  --group-size 1048576 \
  --runs 3
```

By default, group and index codecs are RAW. This isolates filesystem and
integrity costs from native codec runtime and avoids interpreting a failed
native call as a valid benchmark result. Pass `--compress` only after the native
profile being studied has been validated. The JSON includes archive hashes,
recovered tree hashes, codec counts, selective and full extraction runs,
per-stage medians, and the filesystem mount selected for the output path.

## Captured results

`results_synthetic_extraction_profile.json` contains three-run stage profiles
from the synthetic workload on the WSL Linux filesystem mounted at `/`. The input
tree SHA-256 is `1361005c8081551095cd17c75b33a83899c3adf6b00522b1bd3cb8fb34625c83`.
All three variants recovered that same tree hash. Across the three runs, the
stage medians show full-file filesystem work dominating: staged writes were
1.33–1.50 s, destination promotion 1.60–1.89 s, and preflight 0.41–0.49 s.
Group verification was much smaller: 9 ms for CRC-32 and 13 ms for 21 group
SHA-256 values. The full-call medians were 4.02 s (V2), 3.78 s (V3 file), and
3.99 s (V3 group); outer wall medians, which also hash the input and extracted
trees, were 5.65 s, 5.30 s, and 5.41 s. Outer wall runs varied from 4.51 to
7.01 s, so these are attribution measurements rather than a stable
cross-format performance claim.

The repeated paired V7/V8 extraction check used a RAW V2 archive of the same
synthetic file layout, 1 MiB groups, and five alternating extractions per
version on the same `/tmp` filesystem. V7/V8 selective medians were 95.8/78.8
ms; full extraction medians were 3.746/3.446 s. Timings varied substantially
(the full runs ranged from 3.16 to 4.44 s), so treat the 8% full-extract median
reduction as directional only. The output SHA-256 was identical and the V8
streaming file-hash path avoided the staged-file reread. This small synthetic
result does not replace the missing V7 6,497-file input or the CPython source
corpus.

The `/` filesystem in this WSL instance reports as `wslfs`; `/mnt/c` is a
separate mounted Windows filesystem. Results from those two paths must be
recorded separately because directory creation, promotion, and cleanup costs
can differ substantially.
