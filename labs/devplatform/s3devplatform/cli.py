"""Command-line entry point for the independent S3 developer tools."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .compiler import compiler_status
from .dap import DAPAdapter, serve_stdio
from .package_hub import PackageHub
from .playground import create_server
from .trace import TraceDocument, TraceLimits, trace_source
from .trace.reader import summarize_trace


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="s3dev", description="Independent local developer tools for S3")
    commands = parser.add_subparsers(dest="command", required=True)

    compiler = commands.add_parser("compiler", help="inspect the current S3 compiler checkout")
    compiler_commands = compiler.add_subparsers(dest="compiler_command", required=True)
    compiler_commands.add_parser("info", help="show the current compiler SHA")

    trace = commands.add_parser("trace", help="execute trusted S3 source in the hosted IR emulator and record a trace")
    trace.add_argument("source", type=Path)
    trace.add_argument("--out", type=Path, required=True)
    trace.add_argument("--entry", default="main")
    trace.add_argument("--optimization", choices=("O0", "O1", "O2", "O3"), default="O0")
    trace.add_argument("--max-instructions", type=_positive_int, default=50_000)
    trace.add_argument("--max-events", type=_positive_int, default=100_000)
    trace.add_argument("--max-bytes", type=_positive_int, default=8 * 1024 * 1024)
    trace.add_argument("--max-call-depth", type=_positive_int, default=128)

    summary = commands.add_parser("trace-summary", help="validate and summarize a trace file")
    summary.add_argument("trace", type=Path)

    dap = commands.add_parser("dap", help="serve the postmortem trace-navigation DAP adapter on stdio")

    playground = commands.add_parser("playground", help="start the loopback-only local Playground")
    playground.add_argument("--host", default="127.0.0.1")
    playground.add_argument("--port", type=int, default=8765)

    hub = commands.add_parser("hub", help="inspect and resolve a signed offline S3 registry snapshot")
    hub.add_argument("action", choices=("list", "search", "inspect", "verify", "resolve", "fetch", "workspace-lock"))
    hub.add_argument("--registry", type=Path)
    hub.add_argument("--origin")
    hub.add_argument("--trust-store", type=Path)
    hub.add_argument("--workspace", type=Path)
    hub.add_argument("--query")
    hub.add_argument("--name")
    hub.add_argument("--version")
    hub.add_argument("--cache", type=Path, default=Path(".s3hub/cache"))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "compiler":
            status = compiler_status()
            _emit(status)
            return 0 if status["available"] else 2
        if args.command == "trace":
            requested_source = args.source.expanduser().absolute()
            if requested_source.is_symlink() or not requested_source.is_file():
                raise ValueError("trace source must be a regular non-symlink file")
            source_path = requested_source.resolve(strict=True)
            if source_path.stat().st_size > 256 * 1024:
                raise ValueError("trace source must be a regular file no larger than 256 KiB")
            source_bytes = source_path.read_bytes()
            if len(source_bytes) > 256 * 1024:
                raise ValueError("trace source grew beyond the 256 KiB read limit")
            source = source_bytes.decode("utf-8")
            limits = TraceLimits(
                max_source_bytes=256 * 1024,
                max_events=args.max_events,
                max_serialized_bytes=args.max_bytes,
                max_call_depth=args.max_call_depth,
                max_instructions=args.max_instructions,
            )
            trace = trace_source(source, source_name=source_path.name, entry=args.entry,
                                 optimization=args.optimization, limits=limits)
            _write_text(args.out, trace.json)
            _emit({"trace_id": trace.trace_id, "termination": trace.termination,
                   "truncated": trace.truncated, "events": len(trace.events), "output": str(args.out.resolve())})
            return 0 if trace.termination == "completed" else 1
        if args.command == "trace-summary":
            _emit(summarize_trace(TraceDocument.read(args.trace)))
            return 0
        if args.command == "dap":
            serve_stdio(DAPAdapter(), sys.stdin.buffer, sys.stdout.buffer)
            return 0
        if args.command == "playground":
            server = create_server(args.host, args.port)
            print(f"S3 Playground local URL: http://127.0.0.1:{server.server_port}/", flush=True)
            print("Only loopback clients are accepted; arbitrary execution is disabled.", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
        if args.command == "hub":
            if args.action == "workspace-lock":
                if args.workspace is None or not args.name:
                    raise ValueError("hub workspace-lock requires --workspace and --name")
                lock = PackageHub.resolve_workspace(args.workspace, args.name)
                _emit(lock.payload)
                return 0
            if args.registry is None or args.origin is None or args.trust_store is None:
                raise ValueError("signed registry commands require --registry, --origin, and --trust-store")
            hub = PackageHub(args.registry, expected_origin=args.origin, trust_store_path=args.trust_store)
            if args.action == "list":
                result = {"origin": hub.origin, "publisher": hub.publisher, "generation": hub.generation, "packages": hub.list()}
            elif args.action == "search":
                if not args.query:
                    raise ValueError("hub search requires --query")
                result = {"packages": hub.search(args.query)}
            elif args.action in {"inspect", "verify"}:
                name, version = _required_package(args)
                identity, artifact = hub.inspect(name, version)
                result = {"verified": True, "registry_identity": identity, "package": artifact.payload}
            elif args.action == "resolve":
                name, version = _required_package(args)
                resolution = hub.resolve(name, version)
                result = {"root": resolution.root.name, "lock": hub.lock(name, version)}
            else:
                name, version = _required_package(args)
                paths = hub.fetch(name, version, cache_dir=args.cache)
                result = {"verified": True, "cache_objects": [str(path) for path in paths]}
            _emit(result)
            return 0
        parser.error("unhandled command")
    except Exception as error:
        print(json.dumps({"error": type(error).__name__, "message": str(error)[:1024]}, ensure_ascii=True), file=sys.stderr)
        return 2


def _required_package(args: argparse.Namespace) -> tuple[str, str]:
    if not args.name or not args.version:
        raise ValueError(f"hub {args.action} requires --name and --version")
    return args.name, args.version


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return result


def _emit(value: object) -> None:
    print(json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, default=_json_default))


def _json_default(value: object):
    if hasattr(value, "__dataclass_fields__"):
        return {name: getattr(value, name) for name in value.__dataclass_fields__}
    if hasattr(value, "value"):
        return value.value
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_text(path: Path, value: str) -> None:
    destination = path.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"refusing to overwrite existing output path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".s3dev-", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"output path appeared during trace creation: {destination}")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
