from __future__ import annotations

import platform
import sys
from array import array
from pathlib import Path

import pytest

from bootstrap.s3 import (
    KernelClosedError,
    KernelDefinition,
    KernelExecutionError,
    S3ComputeRuntime,
    S3ComputeToolkit,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.compute.cellular_automata_toolkit import create_cellular_toolkit
from examples.compute.cellular_lab_adapter import CellularLabAdapter

IS_NATIVE_HOST = platform.system() == "Linux" and platform.machine().lower() in {
    "x86_64",
    "amd64",
}

RULE30_TABLE = (0, 1, 1, 1, 1, 0, 0, 0)
RULE110_TABLE = (0, 1, 1, 1, 0, 1, 1, 0)


def _reference_line(state: list[int], table: tuple[int, ...]) -> list[int]:
    padded = [0, *state, 0]
    return [
        table[(padded[index] << 2) | (padded[index + 1] << 1) | padded[index + 2]]
        for index in range(len(state))
    ]


def _reference_cyclic(state: list[int], width: int, height: int) -> list[int]:
    result: list[int] = []
    for row in range(height):
        for column in range(width):
            cell = state[row * width + column]
            target = (cell + 1) % 3
            found = False
            for neighbor_row in range(max(0, row - 1), min(height, row + 2)):
                for neighbor_column in range(max(0, column - 1), min(width, column + 2)):
                    if (neighbor_row, neighbor_column) == (row, column):
                        continue
                    if state[neighbor_row * width + neighbor_column] == target:
                        found = True
            result.append(target if found else cell)
    return result


@pytest.fixture
def native_toolkit():
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    toolkit = create_cellular_toolkit(backend="native")
    try:
        yield toolkit
    finally:
        toolkit.close()


@pytest.mark.parametrize(
    ("name", "table"),
    (("rule30", RULE30_TABLE), ("rule110", RULE110_TABLE)),
)
def test_rule_transition_tables_and_finite_edges(native_toolkit, name, table) -> None:
    kernel = native_toolkit.prepare(name, 3, 1, [0, 0, 0])
    for pattern in range(8):
        state = [(pattern >> 2) & 1, (pattern >> 1) & 1, pattern & 1]
        kernel.reset(state)
        result = kernel.step()
        assert result.backend == "native"
        assert list(kernel.snapshot()) == _reference_line(state, table)

    edge_state = [1, 0, 0]
    kernel.reset(edge_state)
    kernel.step()
    assert list(kernel.snapshot()) == _reference_line(edge_state, table)


@pytest.mark.parametrize(
    ("name", "table"),
    (("rule30", RULE30_TABLE), ("rule110", RULE110_TABLE)),
)
def test_line_kernel_reuse_for_100_generations(native_toolkit, name, table) -> None:
    width = 33
    state = [int(index in (1, 16, 30)) for index in range(width)]
    kernel = native_toolkit.prepare(name, width, 1, state)
    compilation = native_toolkit.runtime.compilation_cache_info
    original_handle = kernel.handle

    assert native_toolkit.prepare(name, width, 1) is kernel
    assert kernel.handle is original_handle
    for _ in range(100):
        kernel.step()
        state = _reference_line(state, table)
        assert list(kernel.snapshot()) == state

    after = native_toolkit.runtime.compilation_cache_info
    assert after.misses == compilation.misses
    assert kernel.metrics.calls == 100
    assert kernel.generation == 100
    assert kernel.buffer_bytes == (width + 2) * 2 * 8


def test_cyclic_ternary_moore_rule_edges_and_repeated_generations(native_toolkit) -> None:
    width, height = 7, 5
    state = [(index * 5 + 1) % 3 for index in range(width * height)]
    kernel = native_toolkit.prepare("cyclic_ternary", width, height, state)
    for _ in range(40):
        kernel.step()
        state = _reference_cyclic(state, width, height)
        assert list(kernel.snapshot()) == state
    assert kernel.metrics.calls == 40
    assert set(kernel.snapshot()) <= {0, 1, 2}


@pytest.mark.parametrize(("name", "rule"), (("conway", "conway"), ("highlife", "highlife")))
def test_toolkit_conway_and_highlife_match_the_v1_adapter(native_toolkit, name, rule) -> None:
    width, height = 9, 7
    initial = [
        int((index * 13 + 5) % 19 < 6)
        for index in range(width * height)
    ]
    kernel = native_toolkit.prepare(name, width, height, initial)
    runtime = S3ComputeRuntime(backend="native")
    try:
        with CellularLabAdapter(runtime, width, height, initial, rule=rule) as adapter:
            for _ in range(12):
                adapter.step()
                kernel.step()
                assert kernel.last_execution is not None
                assert list(kernel.snapshot()) == list(adapter.snapshot())
    finally:
        runtime.close()


def test_toolkit_validates_state_dimensions_and_explicit_selection(native_toolkit) -> None:
    with pytest.raises(KeyError, match="not registered"):
        native_toolkit.prepare("rule_30", 8, 1)
    with pytest.raises(ValueError, match="height=1"):
        native_toolkit.prepare("rule30", 8, 2)
    with pytest.raises(ValueError, match="states must be integers"):
        native_toolkit.prepare("rule30", 3, 1, [0, 2, 1])
    with pytest.raises(TypeError, match="integers"):
        native_toolkit.prepare("cyclic_ternary", 2, 2, [0, True, 1, 2])


def test_toolkit_resize_reset_snapshot_and_external_runtime_ownership() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    runtime = S3ComputeRuntime(backend="native")
    toolkit = create_cellular_toolkit(runtime=runtime)
    try:
        kernel = toolkit.prepare("rule30", 5, 1, [0, 0, 1, 0, 0])
        kernel.step()
        detached = kernel.snapshot()
        detached[0] = 99
        assert kernel.snapshot()[0] != 99
        kernel.resize(7, 1, [0, 0, 0, 1, 0, 0, 0])
        assert kernel.generation == 0
        assert len(kernel.snapshot()) == 7
        with pytest.raises(ValueError, match="resize"):
            toolkit.prepare("rule30", 8, 1)
        toolkit.close()
        assert runtime._closed is False
        new_handle = runtime.prepare_kernel(
            "export fn copy_step(current: &[i64], width: i64, height: i64, next: &mut [i64]) -> i64:\n    return 0\nfn main() -> i64:\n    return 0\n",
            "copy_step",
        )
        new_handle.close()
    finally:
        toolkit.close()
        runtime.close()


def test_closed_prepared_kernel_rejects_execution(native_toolkit) -> None:
    kernel = native_toolkit.prepare("rule30", 3, 1, [0, 1, 0])
    kernel.close()
    with pytest.raises(KernelClosedError):
        kernel.step()


def test_toolkit_preserves_runtime_errors_and_records_failed_step() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    source = """\
export fn fail_step(current: &[i64], width: i64, height: i64, next: &mut [i64]) -> i64:
    return 7
fn main() -> i64:
    return 0
"""
    with S3ComputeToolkit(backend="native") as toolkit:
        toolkit.register(
            KernelDefinition(
                name="fail_step",
                source=source,
                symbol="fail_step",
                valid_states=(0,),
            )
        )
        kernel = toolkit.prepare("fail_step", 1, 1, [0])
        with pytest.raises(KernelExecutionError) as error:
            kernel.step()
        assert error.value.status == 7
        assert kernel.last_error == "KernelExecutionError: S3 kernel returned status 7"
        assert kernel.last_execution is None
        assert kernel.generation == 0
