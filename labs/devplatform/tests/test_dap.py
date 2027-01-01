from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

import pytest

from s3devplatform.compiler import compiler_status, compiler_root, current_compiler_sha
from s3devplatform.dap import DAPAdapter, DAPProtocolError, read_message, write_message
from s3devplatform.trace import trace_source


@pytest.fixture(scope="module", autouse=True)
def current_compiler_required():
    if not compiler_status()["available"]:
        pytest.skip("current S3 compiler sources must be available in this checkout")


def _request(seq: int, command: str, arguments: dict[str, object] | None = None) -> dict[str, object]:
    return {"seq": seq, "type": "request", "command": command, "arguments": arguments or {}}


def _response(messages: list[dict[str, object]]) -> dict[str, object]:
    return next(item for item in messages if item["type"] == "response")


def test_dap_transport_uses_utf8_byte_lengths_and_rejects_bad_framing() -> None:
    request = {"seq": 1, "type": "request", "command": "initialize", "arguments": {"adapterID": "s3-ç"}}
    stream = BytesIO()
    write_message(stream, request)
    encoded = stream.getvalue()
    header, body = encoded.split(b"\r\n\r\n", 1)
    assert int(header.split(b": ")[1]) == len(body)
    assert read_message(BytesIO(encoded)) == request
    with pytest.raises(DAPProtocolError, match="exactly one"):
        read_message(BytesIO(b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}"))
    with pytest.raises(DAPProtocolError, match="outside configured bounds"):
        read_message(BytesIO(b"Content-Length: 4\r\n\r\nnull"), max_body_bytes=3)


def test_dap_launches_real_trace_and_exposes_only_recorded_metadata(tmp_path: Path) -> None:
    compiler_example = compiler_root() / "examples" / "nested_calls.s3"
    source = compiler_example.read_text(encoding="utf-8")
    trace_path = tmp_path / "nested_calls.trace.json"
    trace_path.write_text(trace_source(source, source_name="nested_calls.s3").json, encoding="utf-8")
    adapter = DAPAdapter()

    initialized = adapter.handle(_request(1, "initialize", {"adapterID": "s3-trace"}))
    caps = _response(initialized)["body"]
    assert caps["s3TraceMode"] == "postmortem-navigation"
    assert caps["s3LiveStepping"] is False
    assert caps["supportsConditionalBreakpoints"] is False
    assert any(item.get("event") == "initialized" for item in initialized)

    launched = adapter.handle(_request(2, "launch", {"tracePath": str(trace_path)}))
    assert _response(launched)["success"] is True
    assert _response(launched)["body"]["liveStepping"] is False

    bp = adapter.handle(_request(3, "setBreakpoints", {
        "source": {"path": "nested_calls.s3"},
        "breakpoints": [{"line": 2}, {"line": 500}],
    }))
    assert _response(bp)["body"]["breakpoints"] == [
        {"verified": True, "line": 2},
        {"verified": False, "line": 500, "message": "no recorded instruction at this source line"},
    ]

    configured = adapter.handle(_request(4, "configurationDone"))
    assert any(item.get("event") == "stopped" for item in configured)
    continued = adapter.handle(_request(5, "continue", {"threadId": 1}))
    assert _response(continued)["success"] is True
    assert any(item.get("event") == "stopped" and item["body"]["reason"] == "breakpoint" for item in continued)

    stack = adapter.handle(_request(6, "stackTrace", {"threadId": 1}))
    assert _response(stack)["body"]["totalFrames"] >= 1
    scopes = adapter.handle(_request(7, "scopes", {"frameId": 1}))
    assert "not program locals" in _response(scopes)["body"]["scopes"][0]["name"]
    variables = adapter.handle(_request(8, "variables", {"variablesReference": 1}))
    names = {item["name"] for item in _response(variables)["body"]["variables"]}
    assert "kind" in names and "execution_mode" in names

    unsupported = adapter.handle(_request(9, "evaluate", {"expression": "1 + 1"}))
    assert _response(unsupported)["success"] is False
    disconnected = adapter.handle(_request(10, "disconnect"))
    assert _response(disconnected)["success"] is True
    assert any(item.get("event") == "terminated" for item in disconnected)
