# S3 benchmark campaign

3 full runs on commit `bb00ae581dfabaa5567b15e05d4c348deeaefe59`, Linux x86_64, runner `shared-ci`.

Reproduce the whole thing with one command:

```bash
python tools/s3bench_campaign.py --output-dir benchmarks/results/campaign
```

## What is comparable, and what is not

The manifest measures S3 two ways. The **emulator** runs the S3 assembly inside Python and is timed at kernel scope, which is the same scope as C and Rust, so those three sit in one table. The **native** arm compiles to a Linux x86-64 ELF and is timed at *process* scope, one launch per sample, so most of what it measures is process startup. A process number and a kernel number are never the same question, and this report never divides one by the other.

That leaves the question a compiler is actually judged on, which is how fast its generated code runs. The answer here comes from the in-process kernel measurement below, where S3, C and Rust each expose one function behind the same C ABI and the timer wraps one call to it.

## Kernel scope: S3's emulator against C, Rust and Python

| workload | implementation | ns per loop | loops per sample | against C -O2 |
|---|---|---|---|---|
| `compiler.end_to_end.v1` | python-reference reference | 256,879,465.5 | 1 | startup-dominated |
| `frontend.candidate.invalid.v1` | python-reference reference | 247,928,537.5 | 1 | startup-dominated |
| `frontend.candidate.valid.v1` | python-reference reference | 249,024,706.0 | 1 | startup-dominated |
| `frontend.parser.invalid.v1` | python-reference reference | 252,665,194.5 | 1 | startup-dominated |
| `frontend.parser.valid.v1` | python-reference reference | 252,618,229.0 | 1 | startup-dominated |
| `frontend.tokenizer.valid.v1` | python-reference reference | 334,708,350.5 | 1 | startup-dominated |
| `runtime.aggregate.enum.match.v1` | s3 O0 | 194,431.6 | 2,000 | – |
| `runtime.aggregate.enum.match.v1` | s3 O1 | 237,578.3 | 900 | – |
| `runtime.aggregate.record.return.v1` | s3 O0 | 70,669.7 | 3,000 | – |
| `runtime.aggregate.record.return.v1` | s3 O1 | 72,136.5 | 3,000 | – |
| `runtime.aggregate.sret.width3.v1` | s3 O0 | 140,456.4 | 2,000 | – |
| `runtime.aggregate.sret.width3.v1` | s3 O1 | 130,895.9 | 2,000 | – |
| `runtime.array.copy.tryte.v1` | c O0 | 23.8 | 1,000,000 | 2.4x |
| `runtime.array.copy.tryte.v1` | c O2 | 10.1 | 1,000,000 | 1.0x |
| `runtime.array.copy.tryte.v1` | python-reference reference | 255,545,807.0 | 1 | startup-dominated |
| `runtime.array.copy.tryte.v1` | rust opt-level=0 | 44.0 | 1,000,000 | 4.4x |
| `runtime.array.copy.tryte.v1` | rust opt-level=2 | 2.1 | 1,000,000 | 0.2x |
| `runtime.array.copy.tryte.v1` | s3 O0 | 595,239.5 | 400 | 58,920.1x |
| `runtime.array.copy.tryte.v1` | s3 O1 | 612,838.2 | 400 | 60,662.1x |
| `runtime.array.sum.tryte.v1` | c O0 | 20.2 | 1,000,000 | 2.3x |
| `runtime.array.sum.tryte.v1` | c O2 | 8.6 | 1,000,000 | 1.0x |
| `runtime.array.sum.tryte.v1` | python-reference reference | 260,383,072.0 | 1 | startup-dominated |
| `runtime.array.sum.tryte.v1` | rust opt-level=0 | 45.6 | 1,000,000 | 5.3x |
| `runtime.array.sum.tryte.v1` | rust opt-level=2 | 2.3 | 1,000,000 | 0.3x |
| `runtime.array.sum.tryte.v1` | s3 O0 | 174,311.5 | 2,000 | 20,222.2x |
| `runtime.array.sum.tryte.v1` | s3 O1 | 144,863.0 | 2,000 | 16,805.8x |
| `runtime.call.chain.v1` | c O0 | 16.7 | 1,000,000 | 4.3x |
| `runtime.call.chain.v1` | c O2 | 3.9 | 1,000,000 | 1.0x |
| `runtime.call.chain.v1` | python-reference reference | 262,191,144.0 | 1 | startup-dominated |
| `runtime.call.chain.v1` | rust opt-level=0 | 24.5 | 1,000,000 | 6.3x |
| `runtime.call.chain.v1` | rust opt-level=2 | 2.4 | 1,000,000 | 0.6x |
| `runtime.call.chain.v1` | s3 O0 | 273,995.3 | 800 | 70,609.6x |
| `runtime.call.chain.v1` | s3 O1 | 306,068.3 | 1,200 | 78,874.9x |
| `runtime.recursion.bounded.v1` | c O0 | 287.6 | 1,000,000 | 2.1x |
| `runtime.recursion.bounded.v1` | c O2 | 137.6 | 1,000,000 | 1.0x |
| `runtime.recursion.bounded.v1` | python-reference reference | 256,377,740.0 | 1 | startup-dominated |
| `runtime.recursion.bounded.v1` | rust opt-level=0 | 387.7 | 600,000 | 2.8x |
| `runtime.recursion.bounded.v1` | rust opt-level=2 | 214.2 | 1,000,000 | 1.6x |
| `runtime.recursion.bounded.v1` | s3 O0 | 6,451,339.5 | 40 | 46,872.7x |
| `runtime.recursion.bounded.v1` | s3 O1 | 6,917,181.5 | 60 | 50,257.3x |
| `runtime.scalar.accumulate.v1` | c O0 | 4.0 | 1,000,000 | 3.0x |
| `runtime.scalar.accumulate.v1` | c O2 | 1.3 | 1,000,000 | 1.0x |
| `runtime.scalar.accumulate.v1` | python-reference reference | 254,879,148.0 | 1 | startup-dominated |
| `runtime.scalar.accumulate.v1` | rust opt-level=0 | 13.0 | 1,000,000 | 9.7x |
| `runtime.scalar.accumulate.v1` | rust opt-level=2 | 2.2 | 1,000,000 | 1.6x |
| `runtime.scalar.accumulate.v1` | s3 O0 | 166,540.4 | 2,000 | 123,989.7x |
| `runtime.scalar.accumulate.v1` | s3 O1 | 130,018.4 | 2,000 | 96,798.9x |
| `runtime.scalar.branch.v1` | c O0 | 9.7 | 1,000,000 | 4.1x |
| `runtime.scalar.branch.v1` | c O2 | 2.4 | 1,000,000 | 1.0x |
| `runtime.scalar.branch.v1` | python-reference reference | 262,858,218.0 | 1 | startup-dominated |
| `runtime.scalar.branch.v1` | rust opt-level=0 | 18.3 | 1,000,000 | 7.7x |
| `runtime.scalar.branch.v1` | rust opt-level=2 | 2.2 | 1,000,000 | 0.9x |
| `runtime.scalar.branch.v1` | s3 O0 | 271,868.4 | 800 | 113,885.5x |
| `runtime.scalar.branch.v1` | s3 O1 | 272,541.0 | 800 | 114,167.2x |
| `runtime.text.scan.v1` | c O0 | 65.8 | 1,000,000 | 5.7x |
| `runtime.text.scan.v1` | c O2 | 11.6 | 1,000,000 | 1.0x |
| `runtime.text.scan.v1` | python-reference reference | 252,369,836.5 | 1 | startup-dominated |
| `runtime.text.scan.v1` | rust opt-level=0 | 182.4 | 1,000,000 | 15.7x |
| `runtime.text.scan.v1` | rust opt-level=2 | 13.3 | 1,000,000 | 1.1x |
| `runtime.text.scan.v1` | s3 O0 | 18,628.7 | 20,000 | 1,605.9x |
| `runtime.text.scan.v1` | s3 O1 | 18,932.7 | 20,000 | 1,632.1x |
| `science.similarity-distance.v1` | c O0 | 116,197.7 | 2,000 | 3.6x |
| `science.similarity-distance.v1` | c O2 | 32,629.8 | 6,000 | 1.0x |
| `science.similarity-distance.v1` | python-reference reference | 2,205,844.3 | 120 | 67.6x |
| `science.similarity-distance.v1` | rust opt-level=0 | 661,682.0 | 300 | 20.3x |
| `science.similarity-distance.v1` | rust opt-level=2 | 28,402.8 | 14,000 | 0.9x |
| `science.similarity-distance.v1` | s3 O0 | 7,523,841,388.5 | 1 | 230,581.8x |
| `science.similarity-distance.v1` | s3 O1 | 4,980,307,599.5 | 1 | 152,630.6x |
| `science.statistics-matrix.v1` | c O0 | 196,412.1 | 2,000 | 4.3x |
| `science.statistics-matrix.v1` | c O2 | 46,117.2 | 5,000 | 1.0x |
| `science.statistics-matrix.v1` | python-reference reference | 1,885,352.5 | 140 | 40.9x |
| `science.statistics-matrix.v1` | rust opt-level=0 | 589,664.2 | 400 | 12.8x |
| `science.statistics-matrix.v1` | rust opt-level=2 | 43,419.3 | 5,000 | 0.9x |
| `science.statistics-matrix.v1` | s3 O0 | 10,225,561,886.5 | 1 | 221,729.7x |
| `science.statistics-matrix.v1` | s3 O1 | 6,848,988,927.0 | 1 | 148,512.6x |
| `science.structural-comparison.v1` | c O0 | 175,821.6 | 2,000 | 3.7x |
| `science.structural-comparison.v1` | c O2 | 47,180.8 | 5,000 | 1.0x |
| `science.structural-comparison.v1` | python-reference reference | 2,179,623.7 | 120 | 46.2x |
| `science.structural-comparison.v1` | rust opt-level=0 | 733,884.4 | 300 | 15.6x |
| `science.structural-comparison.v1` | rust opt-level=2 | 46,281.8 | 5,000 | 1.0x |
| `science.structural-comparison.v1` | s3 O0 | 7,898,122,140.0 | 1 | 167,401.1x |
| `science.structural-comparison.v1` | s3 O1 | 5,417,477,356.5 | 1 | 114,823.7x |

C at `-O2` is the baseline column. The emulator is a Python interpreter for S3 assembly, so a ratio in the thousands is what it is: the figure to read from this table is whether O1 beats O0 and whether the checksums agree, not how S3 compares with a C compiler.

**`startup-dominated` is a finding, not a formatting choice.** The calibrator raises the loop count until a sample lasts long enough to time. The Python reference arm is launched as a process, and that launch plus the reference module's imports already costs about a quarter of a second, which is long enough, so the calibrator settles on one loop per sample and the workload never gets reached. The evidence is in the table itself: compiling a whole program end to end and adding three scalars land within a couple of milliseconds of each other. Two workloads that differ by five orders of magnitude in work cannot both take the same time unless the thing being measured is neither of them. Those rows are a fixed cost wearing a workload's name, and dividing anything by them would produce a ratio with no meaning.

## Native scope: S3's generated code against C and Rust, in process

One kernel, `repeat squared-radius accumulation in the same left-to-right order`, 1000 iterations, each implementation compiled to a shared library and called through the same C ABI. Build, load and setup are outside the timer.

| implementation | ns per iteration | .text bytes | checksum agrees | S3 against it |
|---|---|---|---|---|
| c | 2.153 | 246 | yes | 1.76x slower (1.74x to 1.95x), REGRESSION |
| rust | 2.159 | 227,763 | yes | 1.77x slower (1.74x to 1.94x), REGRESSION |
| s3 | 3.779 | 7,666 | yes | – (it is S3) |

The verdict column is a paired bootstrap on the median ratio (5000 replicates, seed 1401) against a materiality threshold fixed in advance. `zig_status`: TOOLCHAIN_UNAVAILABLE.

## Does O1 beat O0?

Of 26 O1-against-O0 comparisons, 4 are conclusive. The rest are not findings.

| workload | mode | scope | O0 ns/loop | O1 ns/loop | change |
|---|---|---|---|---|---|
| `science.statistics-matrix.v1` | emulator | kernel | 10,525,401,629 | 6,865,265,012 | -34.8% |
| `science.structural-comparison.v1` | emulator | kernel | 8,142,472,838 | 5,417,477,356 | -33.5% |
| `science.statistics-matrix.v1` | native | process | 1,597,902 | 1,127,860 | -29.4% |
| `science.similarity-distance.v1` | native | process | 1,177,613 | 901,646 | -23.4% |

The pattern is worth naming: every conclusive result is on one of the three scientific workloads, which are the only ones with enough work in them for an optimiser to have anything to remove. On the small runtime workloads O1 and O0 cannot be told apart on this machine.

## Repeatability across the runs

108 measurement keys across 19 benchmarks, 3 runs each: 53 stable, 20 usable, 35 unstable.

Stable means amplitude and median coefficient of variation are both at most 10%, usable at most 20%, and everything else is unstable. A third of the keys being unstable is what a shared cloud container does to nanosecond timing, and it is reported rather than smoothed. The full table, key by key, is in `repeatability.md` beside this file.

- warning: Kernel statistics use median_ns_per_loop, never raw median_ns.
- warning: Process statistics represent complete process time per sample, not kernel time.
- warning: Inconclusive O1/O0 changes are not described as regressions or improvements.

## What was left out of the repeatability analysis

The analyser requires every row it reads to be measured and verified. A row that was not is dropped from its benchmark; a benchmark with nothing left is dropped whole. Either way it is listed here, because an implementation that did not run is a finding and not a footnote.

- zig Debug dropped from the analysis (unavailable); the rest of the benchmark was still analysed — on 10 workloads: `runtime.array.copy.tryte.v1`, `runtime.array.sum.tryte.v1`, `runtime.call.chain.v1`, `runtime.recursion.bounded.v1`, `runtime.scalar.accumulate.v1`, `runtime.scalar.branch.v1`, `runtime.text.scan.v1`, `science.similarity-distance.v1`, `science.statistics-matrix.v1`, `science.structural-comparison.v1`
- zig ReleaseFast dropped from the analysis (unavailable); the rest of the benchmark was still analysed — on 10 workloads: `runtime.array.copy.tryte.v1`, `runtime.array.sum.tryte.v1`, `runtime.call.chain.v1`, `runtime.recursion.bounded.v1`, `runtime.scalar.accumulate.v1`, `runtime.scalar.branch.v1`, `runtime.text.scan.v1`, `science.similarity-distance.v1`, `science.statistics-matrix.v1`, `science.structural-comparison.v1`

## Limitations

- Timing comes from a shared cloud container, not a pinned machine with fixed clocks. The repeatability section is the honest read on that: treat `UNSTABLE` rows as noise, not as results.
- Process-scope and kernel-scope numbers are never compared, here or anywhere. The manifest's native arm is process scope.
- The zig implementations in `benchmarks/implementations/zig/` are written for a pre-0.17 zig: they call `std.process.args()` and `std.io.getStdOut()`, both reworked in 0.17. With a 0.17 toolchain installed they fail to build, and `tests/test_s3bench_cross_language.py::test_available_external_toolchains_match_one_checksum` fails with them. That test passes in CI only because CI has no zig. Either pin a supported zig or port those two files; this campaign reports zig as unavailable.
- A ratio is not a claim about either language. It is one kernel, on one machine, at one scope.

