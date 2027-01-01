# S3 labs

Experimental compiler modules live here, outside the supported `bootstrap/s3` core. A lab may use the core, but the
core must not import from `labs/`; `tests/test_layering.py` enforces that boundary.

## Packages

| Package | Scope |
| --- | --- |
| [`arm64`](arm64/README.md) | AArch64 code generation, toolchain, linking, and platform integration. |
| [`compiler_research`](compiler_research/README.md) | Research backends, IR and optimization experiments, numeric and vector analysis. |
| [`concurrency`](concurrency/README.md) | Async execution, synchronization, networking, TLS, and HTTP experiments. |
| [`devplatform`](devplatform/README.md) | Trace/DAP debugging, signed package inspection, local Playground, language server, and LSP transport. |
| [`formal`](formal/README.md) | Independent tryte mathematics and conformance checks against the current compiler checkout. |
| [`gpu`](gpu/README.md) | GPU eligibility, runtime, dispatch, matrix multiplication, and WGSL lowering. |
| [`hardware`](hardware/README.md) | S3 Verified Hardware: S3-TISA, S3-T1 emulator and SystemVerilog RTL, S3 IR → TISA lowering. |
| [`predictive`](predictive/README.md) | Predictive compute and verified GF(2), native, and strategy experiments. |
| [`psychohistory`](psychohistory/README.md) | Dynamical systems, predictors, and native experiment runner. |
| [`science`](science/README.md) | Small S3 numerical kernels checked against independent Python oracles. |
| [`registry`](registry/README.md) | Registry client, transport, TLS, DNS, and crypto-provider experiments. |
| [`selfhost`](selfhost/README.md) | Self-hosting gates, bounded text, assembly parsing, and NG IR decoding. |
| [`tooling`](tooling/README.md) | Build, diagnostics, query, workspace, and release tooling experiments. |
| [`wasm`](wasm/README.md) | Experimental WebAssembly target and backend. |

## Validate

From the repository root, run one lab with `py -3.11 tools/check.py labs --lab <package>`. Run the core and every lab
with `py -3.11 tools/check.py all`. Tests that share fixtures or exercise more than one lab remain under `tests/`.
