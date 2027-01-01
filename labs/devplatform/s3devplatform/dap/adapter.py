"""Declared DAP subset for postmortem trace navigation, not live debugging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..debugger import DebugSessionError, SessionState, TraceSession
from ..trace.schema import TraceDocument


class DAPAdapter:
    def __init__(self) -> None:
        self._out_seq = 1
        self._session: TraceSession | None = None
        self._source_path: str | None = None
        self._configuration_complete = False

    def handle(self, request: dict[str, object]) -> list[dict[str, object]]:
        if request.get("type") != "request":
            return [self._response(request, False, message="only DAP requests are accepted")]
        command = request.get("command")
        if not isinstance(command, str):
            return [self._response(request, False, message="request command is required")]
        arguments = request.get("arguments", {})
        if not isinstance(arguments, dict):
            return [self._response(request, False, message="request arguments must be an object")]
        try:
            body, events = self._dispatch(command, arguments)
            output = [self._response(request, True, body=body)]
            output.extend(self._event(name, event_body) for name, event_body in events)
            return output
        except (ValueError, OSError, DebugSessionError) as error:
            return [self._response(request, False, message=str(error)[:512])]

    def _dispatch(self, command: str, arguments: dict[str, object]) -> tuple[dict[str, object], list[tuple[str, dict[str, object]]]]:
        events: list[tuple[str, dict[str, object]]] = []
        if command == "initialize":
            return ({
                "supportsConfigurationDoneRequest": True,
                "supportsFunctionBreakpoints": True,
                "supportsConditionalBreakpoints": False,
                "supportsStepBack": True,
                "supportsTerminateRequest": False,
                "supportsRestartRequest": False,
                "supportsEvaluateForHovers": False,
                "supportsSetVariable": False,
                "supportsReadMemoryRequest": False,
                "s3TraceMode": "postmortem-navigation",
                "s3LiveStepping": False,
                "s3VariableSnapshots": False,
            }, [("initialized", {})])
        if command == "launch":
            if self._session is not None:
                raise DebugSessionError("this adapter instance already has a trace session")
            trace_path = arguments.get("tracePath")
            if not isinstance(trace_path, str) or not trace_path:
                raise ValueError("launch requires a tracePath")
            trace = TraceDocument.read(trace_path)
            session = TraceSession(trace)
            session.initialize()
            session.launch()
            self._session = session
            self._source_path = _source_name(trace)
            self._configuration_complete = False
            return ({"traceId": trace.trace_id, "mode": session.mode, "liveStepping": False}, events)
        session = self._require_session()
        if command == "configurationDone":
            self._configuration_complete = True
            events.append(("stopped", self._stopped("entry")))
            return ({}, events)
        if command == "setBreakpoints":
            source = arguments.get("source")
            source_path = source.get("path") if isinstance(source, dict) else None
            if not isinstance(source_path, str):
                raise ValueError("setBreakpoints requires source.path")
            raw = arguments.get("breakpoints", [])
            if not isinstance(raw, list):
                raise ValueError("breakpoints must be a list")
            lines = [item.get("line") if isinstance(item, dict) else None for item in raw]
            breakpoints = session.set_source_breakpoints(source_path, lines)
            return ({"breakpoints": [
                {"verified": item.verified, **({"line": item.line} if item.line is not None else {}), **({"message": item.message} if item.message else {})}
                for item in breakpoints
            ]}, events)
        if command == "setFunctionBreakpoints":
            raw = arguments.get("breakpoints", [])
            if not isinstance(raw, list):
                raise ValueError("function breakpoints must be a list")
            names = [item.get("name") if isinstance(item, dict) else None for item in raw]
            breakpoints = session.set_function_breakpoints(names)
            return ({"breakpoints": [
                {"verified": item.verified, **({"message": item.message} if item.message else {})}
                for item in breakpoints
            ]}, events)
        if command == "threads":
            return ({"threads": [{"id": 1, "name": "S3 trace"}]}, events)
        if command == "stackTrace":
            frames = []
            for item in session.stack_trace():
                frame: dict[str, object] = {"id": item["id"], "name": item["name"], "presentationHint": "normal"}
                if isinstance(item.get("line"), int):
                    frame["line"] = item["line"]
                    frame["column"] = item.get("column", 1)
                source = item.get("source") or self._source_path
                if source:
                    frame["source"] = {"name": Path(str(source)).name, "path": str(source)}
                frames.append(frame)
            return ({"stackFrames": frames, "totalFrames": len(frames)}, events)
        if command == "scopes":
            frame_id = arguments.get("frameId")
            if (isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id <= 0
                    or frame_id > len(session.stack_trace())):
                raise ValueError("scopes requires a valid frameId")
            return ({"scopes": [{
                "name": "Recorded trace event (not program locals)",
                "variablesReference": 1,
                "expensive": False,
            }]}, events)
        if command == "variables":
            reference = arguments.get("variablesReference")
            if reference != 1:
                raise ValueError("only recorded trace event metadata is available")
            event = session.current_event.to_dict()
            variables = []
            for name in ("kind", "sequence", "function", "basic_block", "instruction_index", "opcode", "call_depth", "source_location", "execution_mode"):
                value = event[name]
                if value is not None:
                    variables.append({"name": name, "value": str(value), "variablesReference": 0})
            return ({"variables": variables}, events)
        if command in {"continue", "next", "stepIn", "stepOut", "stepBack"}:
            if session.state is not SessionState.PAUSED:
                raise DebugSessionError("trace cursor is not paused")
            if command == "continue":
                event = session.continue_to_breakpoint()
                reason = "breakpoint" if session.state is SessionState.PAUSED else "exited"
            elif command == "next":
                event = session.step_over()
                reason = "step"
            elif command == "stepIn":
                event = session.step_in()
                reason = "step"
            elif command == "stepOut":
                event = session.step_out()
                reason = "step"
            else:
                event = session.step_back()
                reason = "step"
            if command == "continue":
                events.append(("continued", {"threadId": 1, "allThreadsContinued": True}))
            if session.state is SessionState.TERMINATED:
                events.append(("terminated", {}))
            else:
                events.append(("stopped", self._stopped(reason)))
            return ({"allThreadsContinued": True} if command == "continue" else {}), events
        if command == "disconnect":
            session.state = SessionState.TERMINATED
            events.append(("terminated", {}))
            return ({}, events)
        raise ValueError(f"unsupported DAP request: {command}")

    def _stopped(self, reason: str) -> dict[str, object]:
        event = self._require_session().current_event
        body: dict[str, object] = {
            "reason": reason,
            "threadId": 1,
            "allThreadsStopped": True,
            "description": f"Postmortem trace cursor at event {event.sequence}; execution has already completed",
        }
        if event.kind in {"RUNTIME_ERROR", "INSTRUCTION_LIMIT_REACHED", "CALL_DEPTH_LIMIT_REACHED"}:
            body["text"] = event.detail or event.kind
        return body

    def _require_session(self) -> TraceSession:
        if self._session is None:
            raise DebugSessionError("launch a validated trace before this request")
        return self._session

    def _response(self, request: dict[str, object], success: bool, *, body: dict[str, object] | None = None, message: str | None = None) -> dict[str, object]:
        request_seq = request.get("seq", 0)
        if isinstance(request_seq, bool) or not isinstance(request_seq, int):
            request_seq = 0
        response: dict[str, object] = {
            "seq": self._next_seq(), "type": "response", "request_seq": request_seq,
            "success": success, "command": request.get("command", ""),
        }
        if body is not None:
            response["body"] = body
        if message is not None:
            response["message"] = message
        return response

    def _event(self, name: str, body: dict[str, object]) -> dict[str, object]:
        return {"seq": self._next_seq(), "type": "event", "event": name, "body": body}

    def _next_seq(self) -> int:
        current = self._out_seq
        self._out_seq += 1
        return current


def _source_name(trace: TraceDocument) -> str | None:
    for event in trace.events:
        if event.source_location is not None and isinstance(event.source_location.get("file"), str):
            return str(event.source_location["file"])
    return None
