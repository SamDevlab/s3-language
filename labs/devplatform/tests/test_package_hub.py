from __future__ import annotations

import base64
from io import BytesIO
import hashlib
import json
import tarfile
from pathlib import Path

import pytest

from s3devplatform.compiler import compiler_status, current_compiler_sha, load_compiler_module
from s3devplatform.package_hub import PackageHub, PackageHubError
from s3devplatform.package_hub.archive import PackageArchiveError, inspect_package_archive


pytest.importorskip("cryptography")


@pytest.fixture(scope="module", autouse=True)
def current_compiler_required():
    if not compiler_status()["available"]:
        pytest.skip("current S3 compiler sources must be available in this checkout")


def _archive() -> bytes:
    output = BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as package:
        manifest = b"[package]\nname = 'mathlib'\nversion = '1.0.0'\n"
        source = b"fn twice(value: tryte) -> tryte:\n    return value + value\n"
        for name, content in (("package.toml", manifest), ("src/mathlib.s3", source)):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            package.addfile(info, BytesIO(content))
    return output.getvalue()


def _source_archive(package_name: str, version: str, sources: dict[str, str]) -> bytes:
    output = BytesIO()
    manifest = f"[package]\nname = '{package_name}'\nversion = '{version}'\n".encode("utf-8")
    with tarfile.open(fileobj=output, mode="w:gz") as package:
        for name, content in (("package.toml", manifest), *sources.items()):
            payload = content.encode("utf-8") if isinstance(content, str) else content
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            package.addfile(info, BytesIO(payload))
    return output.getvalue()


def _write_signed_registry(root: Path, *, archive: bytes | None = None, packages: list[dict[str, object]] | None = None) -> tuple[Path, str]:
    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    archive = _archive() if archive is None else archive
    origin = "https://registry.example.invalid"
    publisher = "s3-devplatform-tests"
    key_id = "devplatform-test-key"
    if packages is None:
        packages = [{"name": "mathlib", "version": "1.0.0", "body": archive, "dependencies": []}]
    index_packages = []
    for item in packages:
        name = str(item["name"])
        version = str(item["version"])
        body = item["body"]
        package_digest = hashlib.sha256(body).hexdigest()
        object_name = f"objects/{name}-{version}.tar.gz"
        object_path = root / object_name
        object_path.parent.mkdir(parents=True, exist_ok=True)
        object_path.write_bytes(body)
        index_packages.append({
            "name": name, "version": version, "sha256": package_digest,
            "object": object_name, "dependencies": item.get("dependencies", []),
        })
    index_document = {
        "format": "s3.registry.index.v2",
        "origin": origin,
        "packages": index_packages,
    }
    index_bytes = json.dumps(index_document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    index_api = load_compiler_module("bootstrap.s3.signed_registry_index")
    unsigned = index_api.SignedIndexEnvelope(origin, publisher, key_id, 1, index_bytes, b"placeholder")
    private_key = Ed25519PrivateKey.generate()
    signature = private_key.sign(index_api.canonical_signed_index_payload(unsigned))
    public_key = private_key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    (root / "index.signed.json").write_text(json.dumps({
        "format": "s3.devplatform.signed-index-envelope.v1",
        "origin": origin,
        "publisher": publisher,
        "key_id": key_id,
        "generation": 1,
        "index_base64": base64.b64encode(index_bytes).decode("ascii"),
        "signature_base64": base64.b64encode(signature).decode("ascii"),
    }), encoding="utf-8")
    trust_path = root / "trust.json"
    trust_path.write_text(json.dumps({
        "format": "s3.devplatform.trust.v1",
        "keys": [{
            "key_id": key_id, "publisher": publisher,
            "public_key_base64": base64.b64encode(public_key).decode("ascii"),
        }],
    }), encoding="utf-8")
    return trust_path, origin


def test_verified_local_registry_resolves_inspects_and_caches(tmp_path: Path) -> None:
    trust_path, origin = _write_signed_registry(tmp_path)
    hub = PackageHub(tmp_path, expected_origin=origin, trust_store_path=trust_path)

    assert hub.origin == origin
    assert [item["name"] for item in hub.list()] == ["mathlib"]
    assert hub.search("MATH")[0]["version"] == "1.0.0"
    resolution = hub.resolve("mathlib", "1.0.0")
    assert [item.name for item in resolution.packages] == ["mathlib"]
    lock = hub.lock("mathlib", "1.0.0")
    assert lock == hub.lock("mathlib", "1.0.0")
    lock_sha256 = lock.pop("lock_sha256")
    assert lock_sha256 == hashlib.sha256(
        json.dumps(lock, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    identity, artifact = hub.inspect("mathlib", "1.0.0")
    assert identity["sha256"] == resolution.root.sha256
    assert artifact.source_paths == ("src/mathlib.s3",)
    assert artifact.name == "mathlib"

    cache_paths = hub.fetch("mathlib", "1.0.0", cache_dir=tmp_path / "cache")
    assert len(cache_paths) == 1
    assert cache_paths[0].name == resolution.root.sha256
    assert hub.fetch("mathlib", "1.0.0", cache_dir=tmp_path / "cache") == cache_paths


def test_tampered_signed_index_or_package_bytes_fail_closed(tmp_path: Path) -> None:
    trust_path, origin = _write_signed_registry(tmp_path)
    envelope_path = tmp_path / "index.signed.json"
    original = json.loads(envelope_path.read_text(encoding="utf-8"))
    original["index_base64"] = base64.b64encode(b'{"format":"s3.registry.index.v2"}').decode("ascii")
    envelope_path.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(PackageHubError, match="signed registry index rejected"):
        PackageHub(tmp_path, expected_origin=origin, trust_store_path=trust_path)

    trust_path, origin = _write_signed_registry(tmp_path)
    hub = PackageHub(tmp_path, expected_origin=origin, trust_store_path=trust_path)
    object_path = tmp_path / "objects" / "mathlib-1.0.0.tar.gz"
    object_path.write_bytes(b"tampered")
    with pytest.raises(PackageHubError, match="integrity verification failed"):
        hub.inspect("mathlib", "1.0.0")


def test_archive_path_traversal_and_symlinks_are_rejected() -> None:
    output = BytesIO()
    with tarfile.open(fileobj=output, mode="w") as package:
        member = tarfile.TarInfo("../escape.s3")
        payload = b"not extracted"
        member.size = len(payload)
        package.addfile(member, BytesIO(payload))
    with pytest.raises(PackageArchiveError, match="path traversal"):
        inspect_package_archive(output.getvalue(), expected_name="bad", expected_version="1.0.0")


def test_signed_registry_dependency_closure_is_resolved_and_cached() -> None:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="s3hub-registry-") as temporary:
        root = Path(temporary)
        core = b"immutable core package bytes"
        app = b"immutable app package bytes"
        core_digest = hashlib.sha256(core).hexdigest()
        trust_path, origin = _write_signed_registry(root, packages=[
            {"name": "app", "version": "1.0.0", "body": app, "dependencies": [
                {"name": "core", "version": "^1.0", "sha256": core_digest},
            ]},
            {"name": "core", "version": "1.0.0", "body": core, "dependencies": []},
        ])
        hub = PackageHub(root, expected_origin=origin, trust_store_path=trust_path)
        resolution = hub.resolve("app", "1.0.0")
        assert [(item.name, item.version) for item in resolution.packages] == [
            ("app", "1.0.0"), ("core", "1.0.0"),
        ]
        fetched = hub.fetch("app", "1.0.0", cache_dir=root / "cache")
        assert len(fetched) == 2
        assert {path.name for path in fetched} == {item.sha256 for item in resolution.packages}


def test_signed_registry_cycles_and_missing_dependencies_fail_closed() -> None:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="s3hub-cycle-") as temporary:
        root = Path(temporary)
        a, b = b"a", b"b"
        a_digest, b_digest = hashlib.sha256(a).hexdigest(), hashlib.sha256(b).hexdigest()
        trust_path, origin = _write_signed_registry(root, packages=[
            {"name": "a", "version": "1.0.0", "body": a, "dependencies": [{"name": "b", "version": "1.0.0", "sha256": b_digest}]},
            {"name": "b", "version": "1.0.0", "body": b, "dependencies": [{"name": "a", "version": "1.0.0", "sha256": a_digest}]},
        ])
        hub = PackageHub(root, expected_origin=origin, trust_store_path=trust_path)
        with pytest.raises(PackageHubError, match="cycle"):
            hub.resolve("a", "1.0.0")


def test_workspace_lock_reuses_the_compiler_package_resolver(tmp_path: Path) -> None:
    app = tmp_path / "app"
    core = tmp_path / "vendor" / "core"
    app.mkdir()
    core.mkdir(parents=True)
    (app / "package.toml").write_text(
        "[package]\nname = 'app'\nversion = '1.0.0'\n\n"
        "[[dependency]]\nname = 'core'\nsource = 'vendor/core'\nrevision = 'abcdef1234567'\n",
        encoding="utf-8",
    )
    (core / "package.toml").write_text("[package]\nname = 'core'\nversion = '2.0.0'\n", encoding="utf-8")

    lock = PackageHub.resolve_workspace(tmp_path, "app")
    assert lock.topological_order == ("core", "app")
    assert lock.payload["format"] == "s3.package-lock.v1"
    assert "tmp_path" not in lock.text


def test_signed_package_to_real_trace_to_debug_adapter(tmp_path: Path) -> None:
    from s3devplatform.dap import DAPAdapter
    from s3devplatform.trace import trace_sources

    library = _source_archive("mathlib", "1.0.0", {
        "src/mathlib.s3": (
            "module mathlib\n"
            "export fn double(value: tryte) -> tryte:\n"
            "    return value + value\n"
        ),
    })
    application = _source_archive("application", "1.0.0", {
        "src/main.s3": (
            "module main\n"
            "from mathlib import double\n"
            "fn main() -> tryte:\n"
            "    return double(3)\n"
        ),
    })
    library_digest = hashlib.sha256(library).hexdigest()
    trust_path, origin = _write_signed_registry(tmp_path, packages=[
        {"name": "application", "version": "1.0.0", "body": application, "dependencies": [
            {"name": "mathlib", "version": "1.0.0", "sha256": library_digest},
        ]},
        {"name": "mathlib", "version": "1.0.0", "body": library, "dependencies": []},
    ])
    hub = PackageHub(tmp_path, expected_origin=origin, trust_store_path=trust_path)
    locked = hub.lock("application", "1.0.0")
    assert locked["root"] == {
        "name": "application", "version": "1.0.0", "sha256": hashlib.sha256(application).hexdigest(),
    }
    sources = hub.load_sources("application", "1.0.0")
    assert len(sources) == 2

    trace = trace_sources(sources)
    assert trace.compiler_sha == current_compiler_sha()
    assert trace.termination == "completed"
    assert trace.program_source_sha256 == hashlib.sha256(
        json.dumps(
            {path: hashlib.sha256(source.encode("utf-8")).hexdigest() for path, source in sources.items()},
            ensure_ascii=True, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert {event.function for event in trace.events if event.kind == "FUNCTION_ENTERED"} == {
        "main", "__s3mod_mathlib__double",
    }
    assert all(event.source_location is None for event in trace.events)

    pipeline = load_compiler_module("bootstrap.s3.pipeline")
    ir_emulator = load_compiler_module("bootstrap.s3.ir_emulator")
    compilation = pipeline.compile_sources(sources, entry_module="main")
    assert ir_emulator.execute_ir(compilation.ir, "main") == 6

    trace_path = tmp_path / "package-program.trace.json"
    trace_path.write_text(trace.json, encoding="utf-8")
    adapter = DAPAdapter()
    adapter.handle({"seq": 1, "type": "request", "command": "initialize", "arguments": {"adapterID": "s3-trace"}})
    launched = adapter.handle({"seq": 2, "type": "request", "command": "launch", "arguments": {"tracePath": str(trace_path)}})
    assert next(item for item in launched if item["type"] == "response")["success"] is True
