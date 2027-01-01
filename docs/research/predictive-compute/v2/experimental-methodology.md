# Experimental Methodology — S3 Predictive Compute V2

## 1. Comparison Baselines

Every accelerated path must be evaluated fairly against **both** idiomatic S3 and native compiled baselines:
1. `S3_CONVENTIONAL_COMPUTE`: Unmodified S3 IR / `S3ComputeToolkit` / loop step-by-step execution.
2. `S3_PREDICTIVE_V1`: V1 Python implementation (`predictive_compute.py`).
3. `S3_PREDICTIVE_V2`: V2 IR Recognizer + Proof-Aware Engine + GF(2) + Hashlife V2 + Strategy Selector.
4. `C11_PREDICTIVE_REFERENCE`: Compiled `-O3` C11 cycle detection + bit-packed steppers.
5. `C11_CONVENTIONAL_REFERENCE`: Compiled `-O3` C11 direct iterative loop / bitboard CA reference.

## 2. Measurement Controls

- **Warm-up & Repeats:** Multiple repeated runs reporting **median** and **IQR** (or min/median/max) in nanoseconds (`time.perf_counter_ns()`).
- **Discovery + Verification + Execution Breakdown:** Predictive timings MUST report total end-to-end latency $T_{\text{total}} = T_{\text{disc}} + T_{\text{ver}} + T_{\text{exec}}$ against $T_{\text{conv}}$.
- **Cold Cache vs Warm Cache:** Hashlife and memoized engines report cold single-query timings separately from warm-cache / multi-query amortized speedups.
- **Horizon Sweeps:** $T \in \{10, 50, 10^3, 10^6, 10^9, 10^{12}\}$ where mathematically defined (`INT_UNBOUNDED`, `MODULAR`, `GF2`, finite CA).
- **Memory Telemetry:** Record `interned_nodes`, `result_cache_entries`, and `estimated_memory_bytes` / C heap usage.

## 3. Parity & Anti-False-Positive Verification

- **Bit-exactness:** Accelerated output must equal conventional execution bit-for-bit across exhaustive small finite domains, randomized initial states, corners/edges (for finite-boundary CA), and multi-point differential IR checks.
- **Negative controls:** Explicitly verify rejection / safe fallback for Rule 30, Rule 110 (large budget-limited grid), piecewise-perturbed sequences, signed `i64` overflow loops, aliasing/mutating loops, `f64` summation loops, and early-exit `break` loops.

