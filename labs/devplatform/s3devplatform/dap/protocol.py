"""Bounded Content-Length JSON framing for Debug Adapter Protocol messages."""

from __future__ import annotations

import json
from typing import BinaryIO, Any


MAX_DAP_HEADER_BYTES = 8192
MAX_DAP_BODY_BYTES = 1 * 1024 * 1024


class DAPProtocolError(ValueError):
    pass


def _reject_duplicate_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in items:
        if key in output:
            raise DAPProtocolError(f"duplicate JSON field: {key}")
        output[key] = value
    return output


def read_message(stream: BinaryIO, *, max_body_bytes: int = MAX_DAP_BODY_BYTES) -> dict[str, object] | None:
    header = bytearray()
    while not header.endswith(b"\r\n\r\n"):
        byte = stream.read(1)
        if not byte:
            if not header:
                return None
            raise DAPProtocolError("unexpected EOF inside DAP header")
        header.extend(byte)
        if len(header) > MAX_DAP_HEADER_BYTES:
            raise DAPProtocolError("DAP header exceeds configured limit")
    try:
        lines = bytes(header[:-4]).decode("ascii").split("\r\n")
    except UnicodeDecodeError as error:
        raise DAPProtocolError("DAP headers must be ASCII") from error
    lengths = []
    for line in lines:
        name, separator, value = line.partition(":")
        if not separator:
            raise DAPProtocolError("malformed DAP header")
        if name.strip().lower() == "content-length":
            lengths.append(value.strip())
    if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
        raise DAPProtocolError("DAP message requires exactly one decimal Content-Length")
    length = int(lengths[0])
    if length < 1 or length > max_body_bytes:
        raise DAPProtocolError("DAP body size is outside configured bounds")
    chunks = bytearray()
    while len(chunks) < length:
        part = stream.read(length - len(chunks))
        if not part:
            raise DAPProtocolError("unexpected EOF inside DAP body")
        chunks.extend(part)
    body = bytes(chunks)
    try:
        message = json.loads(body.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise DAPProtocolError("DAP body must be one UTF-8 JSON object") from error
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        raise DAPProtocolError("DAP body must contain a message type")
    return message


def write_message(stream: BinaryIO, message: dict[str, object]) -> None:
    body = json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if not body or len(body) > MAX_DAP_BODY_BYTES:
        raise DAPProtocolError("outgoing DAP body exceeds configured limit")
    stream.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii"))
    stream.write(body)
    if hasattr(stream, "flush"):
        stream.flush()


def serve_stdio(adapter, reader: BinaryIO, writer: BinaryIO) -> None:
    while True:
        request = read_message(reader)
        if request is None:
            return
        for message in adapter.handle(request):
            write_message(writer, message)
