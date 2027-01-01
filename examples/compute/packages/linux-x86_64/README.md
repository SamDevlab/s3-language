# S3 Compute V3 sample packages

These five Linux x86-64 package archives were built from the Toolkit V2 S3
kernels using the stable Python compiler and GCC 14.2.0. They are sample
proof-of-concept artifacts for the standalone loader, not a release or a signed
distribution. Rebuild them with `tools/build_compute_packages.py` when the
kernel source, compiler, toolchain, or package format changes.

Extract a package and execute its loader without Python or build tools on the
target:

```sh
tar -xzf conway.tar.gz
./conway/s3-loader ./conway 64 40 20
```

See [`docs/s3-compute-v3-standalone-native.md`](../../../../docs/s3-compute-v3-standalone-native.md)
for the package contract, target dependencies, limits, and security boundary.
Per-archive SHA-256 values and Cloud validation evidence are recorded in
[`reports/s3-compute-v3/cloud-validation.md`](../../../../reports/s3-compute-v3/cloud-validation.md).
