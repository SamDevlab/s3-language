"""Build the files the browser playground serves: the S3 wheel and the example programs.

    python tools/playground/build.py
    python tools/playground/build.py --slim
    python -m http.server --directory tools/playground 8000

Then open http://localhost:8000. With --embed, the wheel goes inside manifest.json. With
--slim, only the pure-Python modules reachable by the browser compiler/emulator are packaged
with maximum deflate compression (eliminating native x86-64, predictive, Docker, and
archival modules unused in Pyodide). With --vendor-pyodide=DIR (a folder with Pyodide 0.27.8,
such as node_modules/pyodide), Pyodide is served from dist/pyodide/ instead of the CDN.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tokenize
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIST = HERE / "dist"
PYODIDE_FILES = ("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")

_SLIM_EXTRA_FILES = (
    "labs/__init__.py",
    "labs/wasm/__init__.py",
    "labs/wasm/backends/__init__.py",
    "labs/wasm/backends/wasm_core/__init__.py",
    "labs/wasm/backends/wasm_core/backend.py",
)
_SLIM_EXCLUDED_DIRS = frozenset({
    "bootstrap/s3/backends/x86_64",
})
_SLIM_EXCLUDED_PREFIXES = (
    "bootstrap/s3/predictive_",
    "bootstrap/s3/compute",
    "bootstrap/s3/ffi",
    "bootstrap/s3/frontend_",
)
_SLIM_EXCLUDED_FILES = frozenset({
    "bootstrap/s3/_demo_bitnet.py",
    "bootstrap/s3/async_frontend.py",
    "bootstrap/s3/async_ir.py",
    "bootstrap/s3/async_language.py",
    "bootstrap/s3/async_modules.py",
    "bootstrap/s3/async_specialization.py",
    "bootstrap/s3/async_validation.py",
    "bootstrap/s3/auto_vectorize.py",
    "bootstrap/s3/c_backend.py",
    "bootstrap/s3/cli.py",
    "bootstrap/s3/compiler_substrate.py",
    "bootstrap/s3/docs_generator.py",
    "bootstrap/s3/dynamic.py",
    "bootstrap/s3/formatter.py",
    "bootstrap/s3/generic_ir.py",
    "bootstrap/s3/generic_lexer.py",
    "bootstrap/s3/generic_parser.py",
    "bootstrap/s3/generic_syntax.py",
    "bootstrap/s3/generic_verifier.py",
    "bootstrap/s3/ir_serialization.py",
    "bootstrap/s3/module_compilation.py",
    "bootstrap/s3/module_graph.py",
    "bootstrap/s3/numeric_abi.py",
    "bootstrap/s3/package_dependencies.py",
    "bootstrap/s3/package_signatures.py",
    "bootstrap/s3/project_container.py",
    "bootstrap/s3/registry_security.py",
    "bootstrap/s3/results.py",
    "bootstrap/s3/s3_docker.py",
    "bootstrap/s3/signed_registry_index.py",
    "bootstrap/s3/source_frontend.py",
    "bootstrap/s3/test_runner.py",
    "bootstrap/s3/whole_program.py",
    "bootstrap/s3/backends/_native_assembly.py",
})


class _SlimAstStripper(ast.NodeTransformer):
    """Strip docstrings, TYPE_CHECKING blocks, and runtime-unused function annotations."""

    def __init__(self) -> None:
        self._in_function = 0

    @staticmethod
    def _strip_body(body: list[ast.stmt], *, strip_docstring: bool) -> list[ast.stmt]:
        stmts = list(body)
        if (
            strip_docstring
            and stmts
            and isinstance(stmts[0], ast.Expr)
            and isinstance(stmts[0].value, ast.Constant)
            and isinstance(stmts[0].value.value, str)
        ):
            stmts = stmts[1:]
        return stmts

    def _visit_suite(self, body: list[ast.stmt], *, strip_docstring: bool) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in self._strip_body(body, strip_docstring=strip_docstring):
            if (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Name)
                and stmt.test.id == "TYPE_CHECKING"
            ):
                if stmt.orelse:
                    out.extend(self._visit_suite(stmt.orelse, strip_docstring=False))
                continue
            visited = self.visit(stmt)
            if visited is None:
                continue
            if isinstance(visited, list):
                out.extend(visited)
            else:
                out.append(visited)
        return out or [ast.Pass()]

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = self._visit_suite(node.body, strip_docstring=True)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        prev = self._in_function
        self._in_function = 0
        node.body = self._visit_suite(node.body, strip_docstring=True)
        self._in_function = prev
        return node

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
        node.returns = None
        args = node.args
        for group in (args.posonlyargs, args.args, args.kwonlyargs):
            for arg in group:
                arg.annotation = None
        if args.vararg is not None:
            args.vararg.annotation = None
        if args.kwarg is not None:
            args.kwarg.annotation = None
        self._in_function += 1
        node.body = self._visit_suite(node.body, strip_docstring=True)
        self._in_function -= 1
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        return self._visit_func(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST | None:
        if self._in_function > 0:
            if node.value is None:
                return None
            return ast.Assign(targets=[node.target], value=self.visit(node.value))
        return self.generic_visit(node)


def _minify_python_source(source: str, filename: str) -> bytes:
    """Losslessly strip comments, docstrings, TYPE_CHECKING, and function annotations for browser wheels."""
    tree = ast.parse(source, filename=filename)
    stripped = _SlimAstStripper().visit(tree)
    ast.fix_missing_locations(stripped)
    unparsed = ast.unparse(stripped)

    out_lines: list[str] = []
    cur_tokens: list[tokenize.TokenInfo] = []
    indent_depth = 0

    def _flush_line(indent: int) -> None:
        if not cur_tokens:
            return
        parts: list[str] = []
        prev_tok: tokenize.TokenInfo | None = None
        for tok in cur_tokens:
            ttype, tstr = tok.type, tok.string
            if prev_tok is not None:
                need_space = False
                pt, ps = prev_tok.type, prev_tok.string
                if pt in (tokenize.NAME, tokenize.NUMBER) and ttype in (
                    tokenize.NAME,
                    tokenize.NUMBER,
                    tokenize.STRING,
                ):
                    need_space = True
                elif pt == tokenize.STRING and ttype in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING):
                    need_space = True
                elif ps == "." and ttype == tokenize.NUMBER:
                    need_space = False
                elif pt == tokenize.NUMBER and tstr == ".":
                    need_space = True
                elif ps in (",", ":", ";") and tstr not in (",", ":", ";", ")", "]", "}"):
                    need_space = False
                elif pt == tokenize.OP and ttype == tokenize.OP:
                    if ps not in ("(", "[", "{", ")", "]", "}", ",", ":", ";", ".") and tstr not in (
                        "(",
                        "[",
                        "{",
                        ")",
                        "]",
                        "}",
                        ",",
                        ":",
                        ";",
                        ".",
                    ):
                        need_space = True
                    elif ps in ("-", "+", "~", "*", "/") and tstr in ("-", "+", "~", "*", "/"):
                        need_space = True
                if need_space:
                    parts.append(" ")
            parts.append(tstr)
            prev_tok = tok
        text = "".join(parts).strip()
        if text:
            out_lines.append((" " * indent) + text)
        cur_tokens.clear()

    line_indent = 0
    for tok in tokenize.generate_tokens(io.StringIO(unparsed).readline):
        ttype = tok.type
        if ttype in (tokenize.ENCODING, tokenize.ENDMARKER, tokenize.COMMENT, tokenize.NL):
            continue
        if ttype == tokenize.INDENT:
            indent_depth += 1
            continue
        if ttype == tokenize.DEDENT:
            indent_depth -= 1
            continue
        if ttype == tokenize.NEWLINE:
            _flush_line(line_indent)
            continue
        if not cur_tokens:
            line_indent = indent_depth
        cur_tokens.append(tok)

    _flush_line(line_indent)
    minified = "\n".join(out_lines) + "\n"
    try:
        compile(minified, filename, "exec")
    except SyntaxError:
        return unparsed.encode("utf-8")
    return minified.encode("utf-8")


def _project_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise RuntimeError("could not locate version in pyproject.toml")
    return match.group(1)


def _is_slim_included(rel_posix: str) -> bool:
    if not rel_posix.endswith(".py"):
        return False
    if not rel_posix.startswith("bootstrap/"):
        return False
    for ex_dir in _SLIM_EXCLUDED_DIRS:
        if rel_posix.startswith(ex_dir + "/"):
            return False
    if rel_posix in _SLIM_EXCLUDED_FILES:
        return False
    if rel_posix.startswith(_SLIM_EXCLUDED_PREFIXES):
        return False
    return True


def build_slim_wheel(out_dir: Path) -> Path:
    """Build a deterministic, max-compressed browser-only pure-Python wheel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    version = _project_version()
    wheel_path = out_dir / f"s3_bootstrap-{version}-py3-none-any.whl"
    dist_info = f"s3_bootstrap-{version}.dist-info"
    fixed_time = (2024, 1, 1, 0, 0, 0)

    records: list[str] = []

    def _add_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
        zi = zipfile.ZipInfo(filename=arcname, date_time=fixed_time)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o644 << 16
        zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        records.append(f"{arcname},sha256={digest},{len(data)}")

    py_files = sorted(
        [
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / "bootstrap").rglob("*.py")
            if _is_slim_included(p.relative_to(ROOT).as_posix())
        ]
        + [rel for rel in _SLIM_EXTRA_FILES if (ROOT / rel).is_file()]
    )
    with zipfile.ZipFile(wheel_path, "w") as zf:
        for rel in py_files:
            raw_source = (ROOT / rel).read_text(encoding="utf-8")
            _add_bytes(zf, rel, _minify_python_source(raw_source, rel))
        metadata = (
            "Metadata-Version: 2.1\n"
            "Name: s3-bootstrap\n"
            f"Version: {version}\n"
            "Summary: S3 browser playground pure-Python compiler and emulator\n"
            "License: Apache-2.0\n"
        ).encode("utf-8")
        wheel_meta = (
            "Wheel-Version: 1.0\n"
            "Generator: s3-playground-slim\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n"
        ).encode("utf-8")
        _add_bytes(zf, f"{dist_info}/METADATA", metadata)
        _add_bytes(zf, f"{dist_info}/WHEEL", wheel_meta)
        record_name = f"{dist_info}/RECORD"
        records.append(f"{record_name},,")
        record_bytes = ("\n".join(records) + "\n").encode("utf-8")
        zi = zipfile.ZipInfo(filename=record_name, date_time=fixed_time)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o644 << 16
        zf.writestr(zi, record_bytes, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return wheel_path


def main() -> int:
    DIST.mkdir(exist_ok=True)
    for old in DIST.glob("*.whl"):
        old.unlink()
    if "--slim" in sys.argv[1:]:
        wheel_file = build_slim_wheel(DIST)
    else:
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(DIST), str(ROOT)], check=True)
        wheels = sorted(DIST.glob("s3_bootstrap-*.whl"))
        if len(wheels) != 1:
            print(f"expected one s3_bootstrap wheel in {DIST}, found {[w.name for w in wheels]}", file=sys.stderr)
            return 1
        wheel_file = wheels[0]
    examples = {path.name: path.read_text(encoding="utf-8") for path in sorted((ROOT / "examples" / "tutorial").glob("*.s3"))}
    manifest = {"wheel": wheel_file.name, "examples": examples}
    vendor = next((arg.split("=", 1)[1] for arg in sys.argv[1:] if arg.startswith("--vendor-pyodide=")), None)
    if vendor:
        # Serve Pyodide from the same origin, for hosts whose security policy blocks downloads from the CDN.
        target = DIST / "pyodide"
        target.mkdir(exist_ok=True)
        total = 0
        for name in PYODIDE_FILES:
            shutil.copyfile(Path(vendor) / name, target / name)
            total += (target / name).stat().st_size
        manifest["pyodide_index"] = "dist/pyodide/"
        manifest["pyodide_bytes"] = total
    if "--embed" in sys.argv[1:]:
        # One self-contained manifest, for hosts that serve only text files.
        manifest["wheel_b64"] = base64.b64encode(wheel_file.read_bytes()).decode("ascii")
    if "--slim" in sys.argv[1:]:
        (DIST / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
    else:
        (DIST / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"playground ready: {wheel_file.name} ({wheel_file.stat().st_size} B), {len(examples)} examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
