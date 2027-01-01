"""Strict loopback-only HTTP server for the local Playground."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import hmac
import ipaddress
import json
from pathlib import Path
import secrets
from urllib.parse import urlsplit

from .service import MAX_RESPONSE_BYTES, MAX_SOURCE_BYTES, PlaygroundApplication, PlaygroundError
MAX_REQUEST_BYTES = MAX_SOURCE_BYTES + 16 * 1024
STATIC_ROOT = Path(__file__).with_name("static")
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


class _PlaygroundServer(HTTPServer):
    request_queue_size = 5
    allow_reuse_address = False

    def __init__(self, server_address, handler, application: PlaygroundApplication):
        self.application = application
        self.api_token = secrets.token_urlsafe(32)
        super().__init__(server_address, handler)

    def get_request(self):
        request, client_address = super().get_request()
        request.settimeout(10)
        return request, client_address


class _Handler(BaseHTTPRequestHandler):
    server: _PlaygroundServer
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/examples":
            if not self._authorized():
                return
            self._json(200, {"examples": self.server.application.examples()})
            return
        static = STATIC_FILES.get(path)
        if static is None:
            self._json(404, {"error": "not found"})
            return
        filename, content_type = static
        try:
            content = (STATIC_ROOT / filename).read_bytes()
        except OSError:
            self._json(500, {"error": "Playground asset unavailable"})
            return
        if filename == "index.html":
            content = content.replace(b"__S3_DEVPLATFORM_TOKEN__", self.server.api_token.encode("ascii"))
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        route = urlsplit(self.path).path
        if not self._is_loopback_peer() or not self._origin_allowed() or not self._authorized():
            return
        if self.headers.get("Transfer-Encoding") is not None:
            self._json(400, {"error": "transfer-encoded request bodies are unsupported"})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "application/json is required"})
            return
        length_text = self.headers.get("Content-Length")
        if length_text is None or not length_text.isascii() or not length_text.isdigit():
            self._json(411, {"error": "a decimal Content-Length is required"})
            return
        length = int(length_text)
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self._json(413, {"error": "request body exceeds configured limit"})
            return
        body = _read_exactly(self.rfile, length)
        if body is None:
            self._json(400, {"error": "request body ended early"})
            return
        try:
            payload = json.loads(body.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
        except (UnicodeError, json.JSONDecodeError, PlaygroundError):
            self._json(400, {"error": "request body must be one UTF-8 JSON object"})
            return
        if not isinstance(payload, dict):
            self._json(400, {"error": "request body must be a JSON object"})
            return
        try:
            if route == "/api/analyze":
                result = self.server.application.analyze(payload.get("source"))
                self._json(200 if result.get("ok") else 422, result)
            elif route in {"/api/run-curated", "/api/trace-curated"}:
                if set(payload) != {"example"}:
                    self._json(400, {"error": "curated execution accepts only the example ID; source text is not accepted"})
                    return
                if route == "/api/run-curated":
                    self._json(200, self.server.application.run_curated(payload["example"]))
                else:
                    self._json(200, self.server.application.trace_curated(payload["example"]))
            else:
                self._json(404, {"error": "not found"})
        except PlaygroundError as error:
            self._json(400, {"error": str(error)[:512]})
        except Exception as error:
            self._json(500, {"error": f"local operation failed: {type(error).__name__}"})

    def _is_loopback_peer(self) -> bool:
        try:
            return ipaddress.ip_address(self.client_address[0]).is_loopback
        except ValueError:
            self._json(403, {"error": "loopback clients only"})
            return False

    def _origin_allowed(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        expected = f"http://127.0.0.1:{self.server.server_port}"
        if origin != expected:
            self._json(403, {"error": "cross-origin requests are not allowed"})
            return False
        return True

    def _authorized(self) -> bool:
        token = self.headers.get("X-S3-DevPlatform-Token", "")
        if not hmac.compare_digest(token, self.server.api_token):
            self._json(403, {"error": "local session token is required"})
            return False
        return True

    def _json(self, status: int, value: dict[str, object]) -> None:
        # Responses always close the connection so a rejected, unread request
        # body cannot be mistaken for a subsequent HTTP/1.1 request.
        self.close_connection = True
        encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(encoded) > MAX_RESPONSE_BYTES:
            status = 500
            encoded = b'{"error":"response exceeds configured limit"}'
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args) -> None:
        # Do not log source code, tokens, or arbitrary request values.
        return


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    try:
        address = ipaddress.ip_address(host)
    except ValueError as error:
        raise ValueError("Playground binds only to an IP loopback address") from error
    if not address.is_loopback:
        raise ValueError("public/non-loopback Playground binds are forbidden")
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("port must be an integer from 0 to 65535")
    return _PlaygroundServer((host, port), _Handler, PlaygroundApplication())


def _no_duplicate_keys(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise PlaygroundError("duplicate JSON request key")
        result[key] = value
    return result


def _read_exactly(stream, length: int) -> bytes | None:
    chunks = bytearray()
    while len(chunks) < length:
        part = stream.read(length - len(chunks))
        if not part:
            return None
        chunks.extend(part)
    return bytes(chunks)
