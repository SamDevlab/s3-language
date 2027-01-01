from __future__ import annotations

import os

import pytest

from s3devplatform.compiler import compiler_status, current_compiler_sha
from s3devplatform.live import ObserverIPCProbe, ProbeError, ProbeState


@pytest.fixture(scope="module", autouse=True)
def current_compiler_required():
    if not compiler_status()["available"]:
        pytest.skip("run the test with this S3 checkout on PYTHONPATH")


def test_worker_pauses_before_ir_instruction_and_resume_advances_real_execution() -> None:
    source = (
        "fn main() -> i64:\n"
        "    a: i64 = 40\n"
        "    b: i64 = 2\n"
        "    return a + b\n"
    )
    with ObserverIPCProbe(source) as probe:
        first = probe.start()
        assert first.state is ProbeState.PAUSED
        assert first.instructions_seen == 1
        assert first.current_instruction is not None
        assert first.worker_pid != os.getpid()
        assert probe.worker_alive

        second = probe.resume()
        assert second.state is ProbeState.PAUSED
        assert second.instructions_seen == first.instructions_seen + 1
        assert second.current_instruction != first.current_instruction
        assert probe.worker_alive

        current = second
        while current.state is ProbeState.PAUSED:
            current = probe.resume()

        assert current.state is ProbeState.COMPLETED
        assert current.result == 42
        assert current.instructions_seen > second.instructions_seen
        assert not probe.worker_alive


def test_probe_rejects_resume_before_a_real_pause() -> None:
    probe = ObserverIPCProbe("fn main() -> i64:\n    return 1\n")
    with pytest.raises(ProbeError, match="resume requires paused state"):
        probe.resume()
