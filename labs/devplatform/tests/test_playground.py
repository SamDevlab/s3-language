from __future__ import annotations

import json
import re
import socket
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from s3devplatform.compiler import compiler_status, current_compiler_sha
from s3devplatform.playground import create_server


@pytest.fixture(scope="module", autouse=True)
def current_compiler_required():
    if not compiler_status()["available"]:
        pytest.skip("current S3 compiler sources must be available in this checkout")


@pytest.fixture
def playground_server():
    server = create_server(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _post(base: str, token: str, route: str, payload: dict[str, object], *, origin: str | None = None):
    headers = {"Content-Type": "application/json", "X-S3-DevPlatform-Token": token}
    if origin is not None:
        headers["Origin"] = origin
    request = Request(base + route, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        response = urlopen(request, timeout=10)
    except HTTPError as error:
        return error.code, json.loads(error.read())
    return response.status, json.loads(response.read())


def test_playground_analysis_is_real_and_invalid_source_has_structured_diagnostics(playground_server) -> None:
    server, base = playground_server
    page = urlopen(base + "/", timeout=5).read().decode()
    token = re.search(r'<meta name="s3-api-token" content="([^"]+)"', page).group(1)
    assert token == server.api_token
    assert "Content-Security-Policy" in urlopen(base + "/").headers
    browser_script = urlopen(base + "/app.js", timeout=5).read().decode()
    assert 'byId("download-trace")' in browser_script
    assert "URL.createObjectURL(blob)" in browser_script

    examples_response = urlopen(Request(base + "/api/examples", headers={"X-S3-DevPlatform-Token": token}), timeout=5)
    status, examples = examples_response.status, json.loads(examples_response.read())
    assert status == 200
    assert [item["id"] for item in examples["examples"]] == ["first.s3", "nested_calls.s3", "recursive_sum.s3"]

    source = examples["examples"][0]["source"]
    status, analysis = _post(base, token, "/api/analyze", {"source": source})
    assert status == 200 and analysis["ok"] is True
    assert analysis["compiler_sha"] == current_compiler_sha()
    assert analysis["ir"]["module"]["functions"]
    assert ".function" in analysis["assembly"]
    assert analysis["source_sha256"] == examples["examples"][0]["source_sha256"]

    status, invalid = _post(base, token, "/api/analyze", {"source": "fn main( -> ???"})
    assert status == 422 and invalid["ok"] is False
    assert invalid["diagnostics"][0]["schema"] == "s3-diagnostic"
    assert invalid["ir"] is None and invalid["assembly"] is None


def test_playground_runs_only_immutable_curated_examples_and_traces_real_events(playground_server) -> None:
    server, base = playground_server
    token = server.api_token
    status, result = _post(base, token, "/api/run-curated", {"example": "first.s3"})
    assert status == 200 and result["ok"] is True
    assert result["mode"] == "CURATED_EXECUTION"
    assert result["result"]["value"] == 6

    status, traced = _post(base, token, "/api/trace-curated", {"example": "nested_calls.s3"})
    assert status == 200
    assert traced["trace"]["events"]
    assert any(item["kind"] == "FUNCTION_ENTERED" and item["function"] == "double" for item in traced["trace"]["events"])

    status, rejected = _post(base, token, "/api/run-curated", {
        "example": "first.s3", "source": "malicious edited text",
    })
    assert status == 400 and "source text is not accepted" in rejected["error"]
    status, rejected = _post(base, token, "/api/run-curated", {"example": "../private.s3"})
    assert status == 400 and "curated example ID" in rejected["error"]


def test_playground_rejects_cross_origin_oversize_and_non_loopback_bind(playground_server) -> None:
    server, base = playground_server
    status, rejected = _post(base, server.api_token, "/api/analyze", {"source": "x"}, origin="http://attacker.invalid")
    assert status == 403

    with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as connection:
        connection.sendall((
            "POST /api/analyze HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{server.server_port}\r\n"
            "Content-Type: application/json\r\n"
            f"X-S3-DevPlatform-Token: {server.api_token}\r\n"
            "Content-Length: 100000\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii"))
        response = connection.recv(4096).decode("iso-8859-1")
    assert "413" in response.split("\r\n", 1)[0]

    with pytest.raises(ValueError, match="public/non-loopback"):
        create_server(host="0.0.0.0", port=0)
