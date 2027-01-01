from __future__ import annotations

from pathlib import Path
import io
import os
import subprocess
import sys
import threading

import pytest

from s3devplatform.compiler import compiler_status, current_compiler_sha
from s3devplatform.dap.protocol import read_message, write_message
from s3devplatform.live.dap import LiveDAPAdapter


ROOT = Path(__file__).resolve().parents[2]
PROGRAM = ROOT / "tests" / "live_debugging" / "fixtures" / "nested_calls.s3"


@pytest.fixture(scope="module", autouse=True)
def current_compiler_required():
    if not compiler_status()["available"]:
        pytest.skip("run the test with this S3 checkout on PYTHONPATH")


class MessageCollector:
    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.messages: list[dict[str, object]] = []

    def __call__(self, message: dict[str, object]) -> None:
        with self.condition:
            self.messages.append(message)
            self.condition.notify_all()

    def wait_for(self, predicate, timeout: float = 8.0) -> list[dict[str, object]]:
        with self.condition:
            assert self.condition.wait_for(lambda: predicate(self.messages), timeout=timeout)
            return list(self.messages)

    def snapshot(self) -> list[dict[str, object]]:
        with self.condition:
            return list(self.messages)


def _request(adapter: LiveDAPAdapter, seq: int, command: str, arguments: dict[str, object] | None = None) -> None:
    adapter.handle({
        "seq": seq,
        "type": "request",
        "command": command,
        "arguments": arguments or {},
    })


def _response(messages: list[dict[str, object]], request_seq: int) -> dict[str, object]:
    return next(
        message for message in messages
        if message.get("type") == "response" and message.get("request_seq") == request_seq
    )


def _event(messages: list[dict[str, object]], name: str, *, occurrence: int = 1) -> dict[str, object]:
    matches = [message for message in messages if message.get("type") == "event" and message.get("event") == name]
    return matches[occurrence - 1]


def _encode_message(message: dict[str, object]) -> bytes:
    buffer = io.BytesIO()
    write_message(buffer, message)
    return buffer.getvalue()


def test_dap_defers_launch_until_configuration_and_reports_observer_only_state() -> None:
    sink = MessageCollector()
    adapter = LiveDAPAdapter(sink, workspace_root=ROOT)
    try:
        _request(adapter, 1, "initialize")
        initialized = sink.snapshot()
        assert initialized[0]["type"] == "response"
        assert initialized[0]["command"] == "initialize"
        assert initialized[1]["event"] == "initialized"

        _request(adapter, 2, "launch", {"program": str(PROGRAM), "stopOnEntry": True})
        assert not any(message.get("request_seq") == 2 for message in sink.snapshot())
        assert adapter._session is not None
        assert adapter._session.snapshot.state.value == "prepared"
        assert adapter._session.snapshot.progress_count == 0

        _request(adapter, 3, "launch", {"program": str(PROGRAM)})
        assert _response(sink.snapshot(), 3)["success"] is False

        _request(adapter, 4, "setBreakpoints", {
            "source": {"path": str(PROGRAM)},
            "breakpoints": [{"line": 2}, {"line": 400}],
        })
        verified = _response(sink.snapshot(), 4)["body"]["breakpoints"]
        assert [item["verified"] for item in verified] == [True, False]
        assert verified[0]["line"] == 2

        # DAP source breakpoints replace the previous set, including an empty set.
        _request(adapter, 5, "setBreakpoints", {"source": {"path": str(PROGRAM)}, "breakpoints": []})
        assert _response(sink.snapshot(), 5)["body"]["breakpoints"] == []

        _request(adapter, 6, "configurationDone")
        stopped_messages = sink.wait_for(lambda messages: any(
            message.get("type") == "event" and message.get("event") == "stopped" for message in messages
        ))
        config_response = _response(stopped_messages, 6)
        launch_response = _response(stopped_messages, 2)
        thread_started = _event(stopped_messages, "thread")
        stopped = _event(stopped_messages, "stopped")
        assert config_response["seq"] < launch_response["seq"] < thread_started["seq"] < stopped["seq"]
        assert stopped["body"]["reason"] == "entry"
        assert stopped["body"]["threadId"] == 1

        _request(adapter, 7, "threads")
        assert _response(sink.snapshot(), 7)["body"]["threads"] == [{"id": 1, "name": "S3 live worker"}]

        _request(adapter, 8, "stackTrace", {"threadId": 1})
        stack_response = _response(sink.snapshot(), 8)
        stack = stack_response["body"]["stackFrames"]
        assert stack and all("observer-derived" in frame["name"] for frame in stack)
        frame_id = stack[0]["id"]
        _request(adapter, 9, "scopes", {"frameId": frame_id})
        assert _response(sink.snapshot(), 9)["body"]["scopes"] == []
        _request(adapter, 10, "variables", {"variablesReference": 123})
        assert _response(sink.snapshot(), 10)["success"] is False
        assert "unsupported" in _response(sink.snapshot(), 10)["message"]

        _request(adapter, 11, "stepIn", {"threadId": 1})
        after_step = sink.wait_for(lambda messages: len([
            message for message in messages if message.get("type") == "event" and message.get("event") == "stopped"
        ]) >= 2)
        assert _response(after_step, 11)["success"] is True
        assert _event(after_step, "invalidated")["body"]["areas"] == ["stacks", "variables"]
        _request(adapter, 12, "scopes", {"frameId": frame_id})
        assert _response(sink.snapshot(), 12)["success"] is False
        assert "stale" in _response(sink.snapshot(), 12)["message"]

        _request(adapter, 13, "terminate")
        terminal = sink.wait_for(lambda messages: any(
            message.get("type") == "event" and message.get("event") == "terminated" for message in messages
        ))
        assert _response(terminal, 13)["success"] is True
        assert _event(terminal, "thread", occurrence=2)["body"] == {"reason": "exited", "threadId": 1}
    finally:
        adapter.close()


def test_dap_rejects_invalid_order_and_paths_without_starting_a_worker() -> None:
    sink = MessageCollector()
    adapter = LiveDAPAdapter(sink, workspace_root=ROOT)
    try:
        _request(adapter, 1, "configurationDone")
        assert _response(sink.snapshot(), 1)["success"] is False
        _request(adapter, 2, "initialize")
        _request(adapter, 3, "continue")
        _request(adapter, 4, "stepIn")
        assert _response(sink.snapshot(), 3)["success"] is False
        assert _response(sink.snapshot(), 4)["success"] is False
        _request(adapter, 5, "launch", {"program": str(ROOT.parent / "outside.s3")})
        invalid = _response(sink.snapshot(), 5)
        assert invalid["success"] is False
        assert "inside the active workspace" in invalid["message"] or "does not exist" in invalid["message"]
    finally:
        adapter.close()


def test_dap_pause_after_exit_fails_and_disconnect_terminates_a_paused_worker() -> None:
    exited_sink = MessageCollector()
    exited_adapter = LiveDAPAdapter(exited_sink, workspace_root=ROOT)
    try:
        _request(exited_adapter, 1, "initialize")
        _request(exited_adapter, 2, "launch", {"program": str(PROGRAM), "stopOnEntry": False})
        _request(exited_adapter, 3, "configurationDone")
        exited_sink.wait_for(lambda messages: any(
            message.get("type") == "event" and message.get("event") == "terminated" for message in messages
        ))
        _request(exited_adapter, 4, "pause")
        assert _response(exited_sink.snapshot(), 4)["success"] is False
        assert "exited" in _response(exited_sink.snapshot(), 4)["message"]
    finally:
        exited_adapter.close()

    paused_sink = MessageCollector()
    paused_adapter = LiveDAPAdapter(paused_sink, workspace_root=ROOT)
    try:
        _request(paused_adapter, 1, "initialize")
        _request(paused_adapter, 2, "launch", {"program": str(PROGRAM), "stopOnEntry": True})
        _request(paused_adapter, 3, "configurationDone")
        paused_sink.wait_for(lambda messages: any(
            message.get("type") == "event" and message.get("event") == "stopped" for message in messages
        ))
        _request(paused_adapter, 4, "disconnect")
        terminal = paused_sink.wait_for(lambda messages: any(
            message.get("type") == "event" and message.get("event") == "terminated" for message in messages
        ))
        assert _response(terminal, 4)["success"] is True
    finally:
        paused_adapter.close()


def test_stdio_process_reads_and_writes_content_length_framed_dap_messages() -> None:
    environment = os.environ.copy()
    environment["S3_LIVE_DEBUG_ROOT"] = str(ROOT)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), environment.get("PYTHONPATH", "")]))
    process = subprocess.Popen(
        [sys.executable, "-m", "s3devplatform.live.dap"],
        cwd=ROOT,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    sink = MessageCollector()

    def read_output() -> None:
        assert process.stdout is not None
        while True:
            try:
                message = read_message(process.stdout)
            except Exception as error:
                sink({"type": "reader-error", "message": str(error)})
                return
            if message is None:
                return
            sink(message)

    reader = threading.Thread(target=read_output, name="s3-live-dap-test-reader", daemon=True)
    reader.start()
    try:
        assert process.stdin is not None
        requests = [
            {"seq": 1, "type": "request", "command": "initialize", "arguments": {}},
            {"seq": 2, "type": "request", "command": "launch", "arguments": {"program": str(PROGRAM)}},
            {"seq": 3, "type": "request", "command": "setBreakpoints", "arguments": {
                "source": {"path": str(PROGRAM)}, "breakpoints": [{"line": 2}],
            }},
            {"seq": 4, "type": "request", "command": "configurationDone", "arguments": {}},
        ]
        process.stdin.write(b"".join(_encode_message(request) for request in requests))
        process.stdin.flush()
        launched = sink.wait_for(lambda messages: any(
            message.get("type") == "event" and message.get("event") == "stopped" for message in messages
        ))
        assert not any(message.get("type") == "reader-error" for message in launched)
        assert _response(launched, 4)["success"] is True
        assert _response(launched, 2)["success"] is True
        assert _response(launched, 3)["body"]["breakpoints"][0]["verified"] is True
        assert _event(launched, "initialized")
        assert _event(launched, "stopped")["body"]["threadId"] == 1

        process.stdin.write(_encode_message({
            "seq": 5, "type": "request", "command": "terminate", "arguments": {},
        }))
        process.stdin.flush()
        terminal = sink.wait_for(lambda messages: any(
            message.get("type") == "event" and message.get("event") == "terminated" for message in messages
        ))
        assert _response(terminal, 5)["success"] is True
        process.stdin.close()
        assert process.wait(timeout=8) == 0
        reader.join(timeout=2)
    finally:
        if process.poll() is None:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            process.terminate()
            process.wait(timeout=5)
        reader.join(timeout=2)
