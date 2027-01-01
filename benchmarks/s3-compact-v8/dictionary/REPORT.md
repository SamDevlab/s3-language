# V8 Native Shared Dictionary Experiment

## Decision

The isolated encoder/decoder is functional as a research prototype. It is a **go** for further isolated measurement and a **no-go for S3C/S3SOLID integration** until its frame contract, performance, memory cost, and compatibility policy are reviewed. The experiment builds from an explicit one-file source list under `benchmarks/s3-compact-v8/dictionary/`; it does not participate in `native_engine.py` discovery.

## V7 failure audit and comparison semantics

The V7 run reported that the encoder returned `-1` for every case, with six new-test failures and ten passes. Earlier attempts also encountered a rejected `to_tryte` call and a duplicate ternary case during compilation. The V7 result was correctly a no-go: there was no passing end-to-end round trip, and the experimental source had been placed under an automatically discovered `native_*.s3` path.

The V8 reproducer compiles and executes comparison expressions through the repository S3 compiler and emulator. It confirms that relational operators such as `<` and `>` return boolean trits: true is `-1`, false is `0`. The separate `<=>` operator returns the ordering trit `-1`, `0`, or `1`. Therefore a comparison such as `input_length > max_length` must reject `-1` and accept `0`; treating `>` as sign-valued would be incorrect. The direct reproducer is `test_s3_comparison_boolean_semantics_are_recorded` in the isolated test module.

## Prototype contract

- Private codec ID: `0x81`; private frame magic/version: `S3D\x01`.
- Each frame records flags, token mode, history length, history limit, match window, checkpoint interval, raw length, block index, and SHA-256 of the frame prefix plus decoded bytes.
- Raw mode stores the block directly. LZ mode uses literal runs of 1–128 bytes and match runs of 3–130 bytes with a 16-bit little-endian backward distance. The decoder supports overlapping copies.
- The native encoder accepts `history || raw_block`. It seeds the match table from history, and then updates the table as it encodes the current block. A 65,536-bucket hash chain is bounded by the configured chain limit.
- Native `tryte` slices cross the current x86-64 FFI as `int16_t *` plus `int64_t` length; `i64` scratch is `int64_t *` plus length. Each exported function takes three slices, or six flattened FFI arguments. Python checks all returned bytes are in `[0,255]`.
- Limits: combined history and input at most 1 MiB; history at most 65,535 bytes; window in `[1, history_limit]`; chain limit in `[1,128]`; block size at most `1 MiB - history_limit`. Encoder scratch is at least `65,536 + combined_length + 3` `i64` cells; its first three cells contain history length, window, and chain limit. Decoder scratch is four cells containing history length, mode, expected output length, and window.
- Checkpoint intervals are explicitly restricted to 8, 16, 32, or 64 blocks. A checkpoint resets history and stores history length zero. Decoding from a checkpoint replays at most the interval's number of blocks to reach a target; this is validated at each supported interval.
- Decoder state advances only after native decode, length checks, and the frame SHA-256 check succeed. The digest is an integrity check, not keyed authentication.

## Verification

Run from the V8 worktree in WSL:

```sh
python3 -m pytest -q -o addopts= tests/test_s3_compact_v8_dictionary.py
```

The suite builds the single S3 module explicitly with `compile_sources`, lowers it to x86-64 FFI assembly, builds a temporary shared library, and exercises native encode/decode. Coverage includes cross-block matches, raw fallback, empty blocks, round trips, all four checkpoint intervals, random-access replay, malformed distances, configured bounds, checksum corruption, and failed-decode state preservation.

The deterministic fixture combines a random 512-byte block, a repeated copy in the next block, and distinct random blocks. For any future speed/ratio benchmark, add fixed-seed corpora for low-entropy text, high-entropy random data, repeated records spanning block boundaries, and mixed binary/text blocks. Compare reset-per-block and shared-history modes at the same block size, window, and checkpoint interval; report compressed bytes, encode/decode throughput, peak scratch, and replay blocks. No performance claim is made by this correctness prototype.

## Remaining integration gates

The Python frame wrapper and the native kernel are deliberately separate from production codecs. Before integration, review the proposed ID and frame version against the archive format, decide how checkpoint metadata is indexed, test hostile frame sizes through the production parser, run corpus benchmarks, and compare native output and behavior across supported platforms/toolchains. The current test is Linux x86-64 only.
