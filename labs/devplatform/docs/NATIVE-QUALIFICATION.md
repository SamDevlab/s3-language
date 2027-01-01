# Native build smoke qualification

## Result

`NATIVE_BUILD=PASS`, `NATIVE_EXECUTION=PASS`, `NATIVE_SOURCE_DEBUGGING=UNQUALIFIED`.

The qualification used the immutable compiler revision `2eab8a43f07b7fc842c4036ea0fb0203a9d41d6c`, fetched by SHA into a detached temporary checkout. The host was an x86-64 Ubuntu Server VM with Linux kernel `7.0.0-31-generic`; GNU `cc`/`gcc`, `readelf`, `nm`, and `objdump` were available. GDB and LLDB were absent. No packages were installed.

The source fixture `examples/first.s3` computes `10 - 4`. The hosted command `python3 -m bootstrap.s3.cli run examples/first.s3` printed `program returned: 6`. The native command `python3 -m bootstrap.s3.cli build examples/first.s3 -o <temporary-path>` produced a statically linked ELF64 x86-64 executable. Running it printed the same `program returned: 6`; the executable's process exit status was 0 (the S3 result is printed by the generated runtime, not used as the OS status).

`readelf` identified `ET_EXEC`, `.text`, and `.symtab`; `nm` found `s3_main`. No `.debug_*` sections were present, so this run does not qualify source-level native debugging or symbol-to-source mapping. The build and binary were created under a verified `/tmp/s3dev-native.*` scratch directory and removed by an exit trap. The campaign left no build or checkout artifacts on a persistent VM path; normal SSH host audit logging may persist.

## Limits and next experiment

This is one correctness smoke fixture against the historical pinned compiler revision, not a performance measurement or qualification of the current S3 checkout. Before claiming native debugging, generate or preserve verified DWARF/source metadata, install or provision GDB/LLDB in a disposable image (not a global VM change), and exercise breakpoints, stack/source mapping, and runtime error locations against the revision under test.
