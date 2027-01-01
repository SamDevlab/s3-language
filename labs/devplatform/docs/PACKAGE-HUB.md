# S3 Package Hub

The Package Hub is an offline, read-only consumer of an S3 Registry v2 snapshot. It uses the current compiler checkout's `SignedRegistryIndexTrust`, `RegistryV2Client`, and `PackageLock.resolve`; it does not define another version resolver or cryptographic format.

## Snapshot layout

```text
registry/
  index.signed.json
  objects/
    <immutable-package-object>
  trust.json                 # caller-managed public keys only
```

`index.signed.json` is the S3 signed-index envelope. Its index records canonical HTTPS origin, immutable package identities, artifact SHA-256 values, object names, and dependency constraints. The object bytes must match the signed digest and their root `package.toml` name/version. `trust.json` has format `s3.devplatform.trust.v1` and contains trusted Ed25519 public keys. Do not put private signing keys in this project or its trust store.

The Hub does not generate or sign registry indices, publish packages, or fetch from the network. Provide a locally available snapshot and explicit expected origin/trust store:

```powershell
s3dev hub list --registry .\registry --origin https://packages.example --trust-store .\trust.json
s3dev hub search --registry .\registry --origin https://packages.example --trust-store .\trust.json --query math
s3dev hub inspect --registry .\registry --origin https://packages.example --trust-store .\trust.json --name mathlib --version 1.0.0
s3dev hub resolve --registry .\registry --origin https://packages.example --trust-store .\trust.json --name app --version 1.0.0
s3dev hub fetch --registry .\registry --origin https://packages.example --trust-store .\trust.json --name app --version 1.0.0 --cache .\.s3hub\cache
s3dev hub workspace-lock --workspace .\workspace --name app
```

`resolve` emits a deterministic `s3.devplatform.registry-lock.v1` object with the signed snapshot generation, key ID, each package digest, and a canonical lock digest. `fetch` writes only digest-named objects to the local cache. Workspace lock resolution delegates to the compiler's existing source/revision lock resolver.

## Verified source-to-trace integration

`PackageHub.load_sources(name, version)` resolves the signed dependency closure, verifies every archive and manifest, decodes UTF-8 `.s3` files, and returns a size-bounded in-memory mapping. It never extracts archive paths. Package source files should declare unique module names; the compiler's `compile_sources` API remains authoritative for imports and semantics.

Pass that mapping to `trace_sources()`. It invokes the current compiler checkout's multi-source pipeline and records real IR observer events. The aggregate source identity is a SHA-256 over canonical JSON mapping logical paths to each source SHA-256. Because the current multi-module IR locations lack a file identity, source locations are omitted rather than guessed. The integration test uses a signed Ed25519 fixture registry containing a library and application, verifies the package closure, compiles/runs the program, records a trace, and launches that trace through the DAP adapter.

This is a trusted-code development workflow, not a sandbox. A valid package signature authenticates publisher/origin and bytes; it does not make arbitrary package execution safe. The browser Playground therefore does not execute packages supplied by users.

## Security boundary

- Signature validation uses the S3 Ed25519 verifier through the `cryptography` package.
- The signed index binds full package object hashes; dependency resolution verifies optional digest pins and rejects missing/conflicting/cyclic packages.
- Package archives are inspected without extraction; path traversal, duplicate paths, links, special files, invalid UTF-8 source, and configured size excesses fail closed.
- Cache objects are stored under SHA-256 names and checked before reuse.
- The repository has no package publish command, remote registry service, private signing key, or generated production trust root.
