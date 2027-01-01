"""Live Debug Adapter Protocol endpoint, separate from trace navigation."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
from typing import Callable

from ..dap.protocol import DAPProtocolError, read_message, write_message
from .session import LiveFrame, LiveLimits, LiveSession, LiveSessionError, LiveSnapshot, LiveState


class LiveDAPAdapter:
    """A single-program live DAP session using the real observer-backed worker."""

    def __init__(
        self,
        emit: Callable[[dict[str, object]], None],
        *,
        workspace_root: str | Path | None = None,
        limits: LiveLimits | None = None,
    ) -> None:
        self._emit_to_client = emit
        self._output_lock = threading.RLock()
        configured_root = workspace_root or os.environ.get("S3_LIVE_DEBUG_ROOT")
        self._workspace_root = None if configured_root is None else Path(configured_root).resolve()
        self._limits = limits or LiveLimits()
        self._out_seq = 1
        self._initialized = False
        self._launch_request: dict[str, object] | None = None
        self._session: LiveSession | None = None
        self._source_path: Path | None = None
        self._configured = False
        self._thread_started = False
        self._terminal_events_sent = False
        self._frame_refs: dict[int, LiveFrame] = {}
        self._next_frame_ref = 1

    def handle(self, request: dict[str, object]) -> None:
        """Handle one DAP request and serialize its immediate response/events."""
        with self._output_lock:
            if request.get("type") != "request":
                self._response(request, False, message="only DAP requests are accepted")
                return
            command = request.get("command")
            if not isinstance(command, str):
                self._response(request, False, message="request command is required")
                return
            arguments = request.get("arguments", {})
            if not isinstance(arguments, dict):
                self._response(request, False, message="request arguments must be an object")
                return
            try:
                self._dispatch(request, command, arguments)
            except (ValueError, OSError, LiveSessionError) as error:
                self._response(request, False, message=str(error)[:512])

    def close(self) -> None:
        session = self._session
        if session is not None:
            session.close()

    def _dispatch(
        self,
        request: dict[str, object],
        command: str,
        arguments: dict[str, object],
    ) -> None:
        if command == "initialize":
            if self._initialized:
                raise LiveSessionError("initialize may only be sent once")
            self._initialized = True
            self._response(request, True, body={
                "supportsConfigurationDoneRequest": True,
                "supportsFunctionBreakpoints": True,
                "supportsConditionalBreakpoints": False,
                "supportsHitConditionalBreakpoints": False,
                "supportsStepBack": False,
                "supportsTerminateRequest": True,
                "supportsTerminateDebuggee": True,
                "supportsRestartRequest": False,
                "supportsEvaluateForHovers": False,
                "supportsSetVariable": False,
                "supportsReadMemoryRequest": False,
                "supportsInvalidatedEvent": True,
                "s3LiveExecution": True,
                "s3ObserverDerivedCallStack": True,
                "s3VariableInspection": False,
            })
            self._event("initialized", {})
            return

        if not self._initialized:
            raise LiveSessionError("initialize must complete before other requests")

        if command == "launch":
            self._launch(request, arguments)
            return
        if command == "configurationDone":
            self._configuration_done(request)
            return
        if command == "setBreakpoints":
            self._set_breakpoints(request, arguments)
            return
        if command == "setFunctionBreakpoints":
            self._set_function_breakpoints(request, arguments)
            return
        if command == "threads":
            if self._session is None or not self._configured:
                raise LiveSessionError("no configured live program")
            self._response(request, True, body={"threads": [{"id": 1, "name": "S3 live worker"}]})
            return
        if command == "stackTrace":
            self._stack_trace(request, arguments)
            return
        if command == "scopes":
            self._scopes(request, arguments)
            return
        if command in {"variables", "evaluate", "setVariable", "readMemory"}:
            self._response(request, False, message="variable and memory inspection are unsupported: the observer does not expose runtime values")
            return
        if command in {"continue", "next", "stepIn", "stepOut"}:
            self._resume(request, command, arguments)
            return
        if command == "pause":
            self._require_thread(arguments)
            session = self._require_session({LiveState.RUNNING, LiveState.STARTING})
            session.pause()
            self._response(request, True, body={})
            return
        if command in {"terminate", "disconnect"}:
            self._terminate(request)
            return
        self._response(request, False, message=f"unsupported DAP request: {command}")

    def _launch(self, request: dict[str, object], arguments: dict[str, object]) -> None:
        if self._session is not None or self._launch_request is not None:
            raise LiveSessionError("this adapter instance already has a live launch")
        if self._workspace_root is None:
            raise ValueError("S3_LIVE_DEBUG_ROOT must identify the active workspace")
        if arguments.get("noDebug") is True:
            raise ValueError("noDebug launch is not supported by the live adapter")
        stop_on_entry = arguments.get("stopOnEntry", True)
        if not isinstance(stop_on_entry, bool):
            raise ValueError("stopOnEntry must be a boolean")
        entry = arguments.get("entry", "main")
        if not isinstance(entry, str) or not entry:
            raise ValueError("entry must be a non-empty function name")
        optimization = arguments.get("optimization", "O0")
        if not isinstance(optimization, str):
            raise ValueError("optimization must be a string")
        program = arguments.get("program")
        if not isinstance(program, str) or not program.strip():
            raise ValueError("launch requires a .s3 program path")
        path = Path(program)
        if not path.is_absolute():
            path = self._workspace_root / path
        try:
            path = path.resolve(strict=False)
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError("program path is invalid") from error
        if not path.is_relative_to(self._workspace_root):
            raise ValueError("program must be inside the active workspace")
        try:
            path = path.resolve(strict=True)
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError("program does not exist or is inaccessible") from error
        if path.suffix.lower() != ".s3" or not path.is_file():
            raise ValueError("program must be a regular .s3 file")
        try:
            if path.stat().st_size > self._limits.max_source_bytes:
                raise ValueError(f"program exceeds {self._limits.max_source_bytes} byte limit")
            source = path.read_text(encoding="utf-8")
        except ValueError:
            raise
        except (OSError, UnicodeError) as error:
            raise ValueError("program could not be read as UTF-8") from error
        session = LiveSession(
            source,
            entry=entry,
            optimization=optimization,
            limits=self._limits,
        )
        prepared = session.prepare()
        if prepared.state is not LiveState.PREPARED:
            detail = prepared.error or f"worker could not prepare program ({prepared.state.value})"
            session.close()
            raise ValueError(detail)
        self._session = session
        self._source_path = path
        self._stop_on_entry = stop_on_entry
        # Per DAP launch/configurationDone ordering, this response is retained
        # until the client has installed breakpoints and completed configuration.
        self._launch_request = request

    def _configuration_done(self, request: dict[str, object]) -> None:
        if self._configured or self._session is None or self._launch_request is None:
            raise LiveSessionError("configurationDone requires one pending launch")
        self._configured = True
        launch_request = self._launch_request
        self._launch_request = None
        session = self._session

        self._response(request, True, body={})
        self._response(launch_request, True, body={
            "processId": session.worker_pid,
            "s3LiveExecution": True,
            "s3VariableInspection": False,
        })
        self._thread_started = True
        self._event("thread", {"reason": "started", "threadId": 1})

        watcher = threading.Thread(target=self._watch_session, args=(session,), name="s3-live-dap-events", daemon=True)
        watcher.start()
        runner = threading.Thread(target=self._start_session, args=(session,), name="s3-live-dap-start", daemon=True)
        runner.start()

    def _start_session(self, session: LiveSession) -> None:
        try:
            session.start(stop_on_entry=self._stop_on_entry)
        except Exception as error:
            try:
                snapshot = session.terminate()
            except Exception:
                snapshot = session.snapshot
                session.close()
            with self._output_lock:
                self._event("output", {"category": "stderr", "output": f"live worker start failed: {error}\n"[:1024]})
                self._terminal_events(snapshot, exit_code=1)

    def _watch_session(self, session: LiveSession) -> None:
        snapshot = session.snapshot
        while snapshot.state not in _terminal_states():
            if snapshot.state is LiveState.PAUSED:
                with self._output_lock:
                    self._event("stopped", self._stopped_body(snapshot))
                return
            snapshot = session.wait_for_change(snapshot.revision)
        with self._output_lock:
            self._terminal_events(snapshot)

    def _set_breakpoints(self, request: dict[str, object], arguments: dict[str, object]) -> None:
        session = self._require_session({LiveState.PREPARED, LiveState.PAUSED, LiveState.RUNNING, LiveState.STARTING})
        source = arguments.get("source")
        source_path = source.get("path") if isinstance(source, dict) else None
        if not isinstance(source_path, str):
            raise ValueError("setBreakpoints requires source.path")
        raw = arguments.get("breakpoints", [])
        if not isinstance(raw, list):
            raise ValueError("breakpoints must be a list")
        if self._same_source(source_path):
            results = session.set_source_breakpoints([
                item.get("line") if isinstance(item, dict) else None for item in raw
            ])
            breakpoints = [
                {
                    "id": index,
                    "verified": item.verified,
                    **({"line": item.line} if item.line is not None else {}),
                    **({"message": item.message} if item.message else {}),
                }
                for index, item in enumerate(results, 1)
            ]
        else:
            # A request for another source replaces only that source's breakpoints;
            # this adapter executes exactly one selected program source.
            breakpoints = [
                {"id": index, "verified": False, "message": "source is not the active program"}
                for index, _ in enumerate(raw, 1)
            ]
        self._response(request, True, body={"breakpoints": breakpoints})

    def _set_function_breakpoints(self, request: dict[str, object], arguments: dict[str, object]) -> None:
        session = self._require_session({LiveState.PREPARED, LiveState.PAUSED, LiveState.RUNNING, LiveState.STARTING})
        raw = arguments.get("breakpoints", [])
        if not isinstance(raw, list):
            raise ValueError("function breakpoints must be a list")
        results = session.set_function_breakpoints([
            item.get("name") if isinstance(item, dict) else None for item in raw
        ])
        self._response(request, True, body={"breakpoints": [
            {
                "id": index,
                "verified": item.verified,
                **({"message": item.message} if item.message else {}),
            }
            for index, item in enumerate(results, 1)
        ]})

    def _stack_trace(self, request: dict[str, object], arguments: dict[str, object]) -> None:
        session = self._require_session({LiveState.PAUSED})
        self._require_thread(arguments)
        start = arguments.get("startFrame", 0)
        levels = arguments.get("levels", 0)
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ValueError("startFrame must be a non-negative integer")
        if isinstance(levels, bool) or not isinstance(levels, int) or levels < 0:
            raise ValueError("levels must be a non-negative integer")
        snapshot = session.snapshot
        frames = list(snapshot.call_stack)
        page = frames[start:] if levels == 0 else frames[start:start + levels]
        output = []
        for frame in page:
            reference = self._next_frame_ref
            self._next_frame_ref += 1
            self._frame_refs[reference] = frame
            item: dict[str, object] = {
                "id": reference,
                "name": f"{frame.name} (observer-derived)",
                "presentationHint": "normal",
            }
            position = frame.position
            if position is not None:
                if position.line is not None:
                    item["line"] = position.line
                    item["column"] = position.column if position.column is not None else 1
                if position.column is not None:
                    item["column"] = position.column
                if self._source_path is not None:
                    item["source"] = {"name": self._source_path.name, "path": str(self._source_path)}
            output.append(item)
        self._response(request, True, body={"stackFrames": output, "totalFrames": len(frames)})

    def _scopes(self, request: dict[str, object], arguments: dict[str, object]) -> None:
        self._require_session({LiveState.PAUSED})
        frame_id = arguments.get("frameId")
        if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id not in self._frame_refs:
            raise ValueError("frameId is stale or was not returned by stackTrace")
        self._response(request, True, body={"scopes": []})

    def _resume(self, request: dict[str, object], command: str, arguments: dict[str, object]) -> None:
        session = self._require_session({LiveState.PAUSED})
        self._require_thread(arguments)
        self._frame_refs.clear()
        operation = {
            "continue": session.continue_,
            "next": session.next,
            "stepIn": session.step_in,
            "stepOut": session.step_out,
        }[command]
        snapshot = operation()
        self._response(request, True, body={"allThreadsContinued": True} if command == "continue" else {})
        self._event("continued", {"threadId": 1, "allThreadsContinued": True})
        self._event("invalidated", {"threadId": 1, "areas": ["stacks", "variables"]})
        if snapshot.state in _terminal_states():
            self._terminal_events(snapshot)
        else:
            threading.Thread(target=self._watch_session, args=(session,), name="s3-live-dap-events", daemon=True).start()

    def _terminate(self, request: dict[str, object]) -> None:
        session = self._session
        self._response(request, True, body={})
        if session is None:
            return
        self._frame_refs.clear()
        snapshot = session.terminate()
        self._terminal_events(snapshot)

    def _terminal_events(self, snapshot: LiveSnapshot, *, exit_code: int | None = None) -> None:
        if self._terminal_events_sent:
            return
        self._terminal_events_sent = True
        self._frame_refs.clear()
        if exit_code is None:
            exit_code = 0 if snapshot.state in {LiveState.EXITED, LiveState.TERMINATED} else 1
        self._event("exited", {"exitCode": exit_code})
        if self._thread_started:
            self._event("thread", {"reason": "exited", "threadId": 1})
        if snapshot.error:
            self._event("output", {"category": "stderr", "output": snapshot.error[:1024] + "\n"})
        self._event("terminated", {})

    def _stopped_body(self, snapshot: LiveSnapshot) -> dict[str, object]:
        reason = snapshot.stop_reason or "pause"
        body: dict[str, object] = {
            "reason": "breakpoint" if reason == "breakpoint" else "step" if reason == "step" else "pause" if reason == "pause" else "entry",
            "threadId": 1,
            "allThreadsStopped": True,
            "description": "Stopped at a pre-instruction point reported by the synchronous compiler observer",
        }
        return body

    def _same_source(self, source: str) -> bool:
        if self._workspace_root is None or self._source_path is None:
            return False
        path = Path(source)
        if not path.is_absolute():
            path = self._workspace_root / path
        try:
            return path.resolve(strict=False) == self._source_path
        except (OSError, RuntimeError, ValueError):
            return False

    def _require_session(self, allowed: set[LiveState]) -> LiveSession:
        session = self._session
        if session is None:
            raise LiveSessionError("launch a .s3 program before this request")
        if session.snapshot.state not in allowed:
            states = ", ".join(sorted(state.value for state in allowed))
            raise LiveSessionError(f"request is invalid while session is {session.snapshot.state.value}; expected {states}")
        return session

    @staticmethod
    def _require_thread(arguments: dict[str, object]) -> None:
        thread_id = arguments.get("threadId", 1)
        if isinstance(thread_id, bool) or not isinstance(thread_id, int) or thread_id != 1:
            raise ValueError("only live worker thread 1 is available")

    def _response(
        self,
        request: dict[str, object],
        success: bool,
        *,
        body: dict[str, object] | None = None,
        message: str | None = None,
    ) -> None:
        request_seq = request.get("seq", 0)
        if isinstance(request_seq, bool) or not isinstance(request_seq, int):
            request_seq = 0
        response: dict[str, object] = {
            "seq": self._next_seq(),
            "type": "response",
            "request_seq": request_seq,
            "success": success,
            "command": request.get("command", ""),
        }
        if body is not None:
            response["body"] = body
        if message is not None:
            response["message"] = message
        self._send(response)

    def _event(self, name: str, body: dict[str, object]) -> None:
        self._send({"seq": self._next_seq(), "type": "event", "event": name, "body": body})

    def _next_seq(self) -> int:
        current = self._out_seq
        self._out_seq += 1
        return current

    def _send(self, message: dict[str, object]) -> None:
        # The caller may be the DAP reader thread or an observer-event thread.
        with self._output_lock:
            self._emit_to_client(message)


def _terminal_states() -> set[LiveState]:
    return {
        LiveState.EXITED,
        LiveState.TERMINATED,
        LiveState.LIMITED,
        LiveState.TIMED_OUT,
        LiveState.CRASHED,
        LiveState.FAILED,
    }


def _serve() -> None:
    output_lock = threading.Lock()

    def emit(message: dict[str, object]) -> None:
        with output_lock:
            write_message(sys.stdout.buffer, message)

    adapter = LiveDAPAdapter(emit)
    try:
        while True:
            try:
                request = read_message(sys.stdin.buffer)
            except DAPProtocolError as error:
                print(f"S3 live DAP protocol error: {error}", file=sys.stderr)
                return
            if request is None:
                return
            adapter.handle(request)
    finally:
        adapter.close()


if __name__ == "__main__":
    _serve()
