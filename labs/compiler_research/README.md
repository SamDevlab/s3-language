# Compiler research lab

Research modules for backend parity, code-generation optimization, IR cleanup, memory and reference analysis, numeric
emulation, native conformance, vector legality, and the experimental ATLAS-RNM neural runtime.

`neural_atlas_v1.py` provides the host adapter for the versioned `s3.v1.neural_atlas_v1` standard-library module. It
is an experimental research API; it is not part of the stable compiler surface.

Run this lab's tests from the repository root with `py -3.11 tools/check.py labs --lab compiler_research`.
