from __future__ import annotations

import ctypes
import gc
import platform
import subprocess
import sys
import threading
from runpy import run_path
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from weakref import ref

import pytest

from bootstrap.s3.compute import (
    KernelClosedError,
    KernelExecutionError,
    KernelTrapError,
    S3ComputeRuntime,
)
from bootstrap.s3 import compute as compute_module
ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "examples/compute/conway.s3").read_text(encoding="utf-8")
CellularLabAdapter = run_path(
    str(ROOT / "examples/compute/cellular_lab_adapter.py")
)["CellularLabAdapter"]
IS_NATIVE_HOST = platform.system() == "Linux" and platform.machine().lower() in {
    "x86_64",
    "amd64",
}


class _CloseAttemptLock:
    def __init__(self, lock) -> None:
        self._lock = lock
        self._watched_thread: int | None = None
        self.attempted = threading.Event()

    def watch_current_thread(self) -> None:
        self._watched_thread = threading.get_ident()

    def __enter__(self):
        if threading.get_ident() == self._watched_thread:
            self.attempted.set()
        self._lock.acquire()
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self._lock.release()


def _blocking_native_function(entered, release):
    def call(*arguments):
        entered.set()
        if not release.wait(timeout=10):
            raise TimeoutError("test native call was not released")
        trap_flag = ctypes.cast(
            arguments[-1], ctypes.POINTER(ctypes.c_int64)
        )
        trap_flag.contents.value = 0
        return 0

    return call


@pytest.fixture(scope="module")
def native_kernels():
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    runtime = S3ComputeRuntime(backend="native")
    conway = runtime.prepare_kernel(SOURCE, "conway_step")
    highlife = runtime.prepare_kernel(SOURCE, "highlife_step")
    yield runtime, conway, highlife
    runtime.close()


def _board(width: int, height: int, coordinates: set[tuple[int, int]]) -> array:
    result = array("q", [0]) * (width * height)
    for column, row in coordinates:
        result[row * width + column] = 1
    return result


def _reference_step(
    source: list[int] | array,
    width: int,
    height: int,
    *,
    highlife: bool = False,
) -> list[int]:
    result = [0] * (width * height)
    for row in range(height):
        for column in range(width):
            neighbors = sum(
                source[neighbor_row * width + neighbor_column]
                for neighbor_row in range(max(0, row - 1), min(height, row + 2))
                for neighbor_column in range(max(0, column - 1), min(width, column + 2))
                if (neighbor_row, neighbor_column) != (row, column)
            )
            alive = source[row * width + column] == 1
            result[row * width + column] = int(
                (alive and neighbors in (2, 3))
                or (not alive and (neighbors == 3 or (highlife and neighbors == 6)))
            )
    return result


def _run_one(kernel, state: array, width: int, height: int) -> array:
    output = array("q", [0]) * (width * height)
    result = kernel.execute(state, width, height, output)
    assert result.status == 0
    return output


def test_conway_empty_isolated_block_and_small_edges(native_kernels) -> None:
    _runtime, conway, _highlife = native_kernels

    empty = array("q", [0]) * 9
    assert list(_run_one(conway, empty, 3, 3)) == [0] * 9

    isolated = _board(5, 5, {(2, 2)})
    assert list(_run_one(conway, isolated, 5, 5)) == [0] * 25

    block = _board(4, 4, {(1, 1), (2, 1), (1, 2), (2, 2)})
    assert _run_one(conway, block, 4, 4) == block

    assert list(_run_one(conway, array("q", [1]), 1, 1)) == [0]
    assert list(_run_one(conway, array("q", [1, 1]), 1, 2)) == [0, 0]


def test_conway_blinker_glider_and_finite_boundary(native_kernels) -> None:
    _runtime, conway, _highlife = native_kernels

    blinker = _board(5, 5, {(1, 2), (2, 2), (3, 2)})
    expected_blinker = _board(5, 5, {(2, 1), (2, 2), (2, 3)})
    assert _run_one(conway, blinker, 5, 5) == expected_blinker

    glider = _board(8, 8, {(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)})
    after_four = glider
    for _ in range(4):
        after_four = _run_one(conway, after_four, 8, 8)
    assert after_four == _board(8, 8, {(2, 1), (3, 2), (1, 3), (2, 3), (3, 3)})

    edge = _board(5, 4, {(0, 0), (1, 0), (0, 1), (4, 3)})
    assert list(_run_one(conway, edge, 5, 4)) == _reference_step(edge, 5, 4)


def test_highlife_birth_at_six_neighbors(native_kernels) -> None:
    _runtime, conway, highlife = native_kernels
    state = _board(3, 3, {(0, 0), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2)})
    conway_next = _run_one(conway, state, 3, 3)
    highlife_next = _run_one(highlife, state, 3, 3)
    assert conway_next[4] == 0
    assert highlife_next[4] == 1
    assert list(highlife_next) == _reference_step(state, 3, 3, highlife=True)


def test_native_kernel_repeats_for_100_generations_without_recompiling(native_kernels) -> None:
    runtime, conway, _highlife = native_kernels
    width, height = 16, 16
    initial = array("q", [int((index * 17 + 5) % 11 < 4) for index in range(width * height)])
    expected = list(initial)
    current = array("q", initial)
    next_buffer = array("q", [0]) * len(current)
    cache_before = runtime.compilation_cache_info

    for _ in range(100):
        conway.execute(current, width, height, next_buffer)
        current, next_buffer = next_buffer, current
        expected = _reference_step(expected, width, height)

    cache_after = runtime.compilation_cache_info
    assert list(current) == expected
    assert cache_after == cache_before
    assert conway.metrics.calls >= 100


def test_native_instruction_budget_is_per_invocation() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    runtime = S3ComputeRuntime(backend="native", max_instructions=1_000)
    try:
        kernel = runtime.prepare_kernel(SOURCE, "conway_step")
        for _ in range(20):
            assert _run_one(kernel, array("q", [0]), 1, 1) == array("q", [0])
        assert kernel.metrics.calls == 20
    finally:
        runtime.close()


def test_native_runtime_trap_returns_to_python() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    runtime = S3ComputeRuntime(backend="native", max_instructions=100)
    try:
        kernel = runtime.prepare_kernel(SOURCE, "conway_step")
        with pytest.raises(KernelTrapError) as error:
            kernel.execute(array("q", [0]), 1, 1, array("q", [0]))
        assert error.value.status == 1
        with pytest.raises(KernelTrapError):
            kernel.execute(array("q", [0]), 1, 1, array("q", [0]))
        assert kernel.closed is False
        assert kernel.metrics.calls == 0
        kernel.close()
        assert kernel.closed
    finally:
        runtime.close()


def test_repeated_native_traps_recover_in_isolated_process() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    source = """\
export fn trap_step(current: &[i64], width: i64, height: i64, next: &mut [i64]) -> i64:
    match width == 1:
        -1:
            return current[width + height]
        0:
            return 0
        1:
            return 0
fn main() -> i64:
    return 0
"""
    program = f"""
from array import array
from bootstrap.s3.compute import KernelTrapError, S3ComputeRuntime
source = {source!r}
runtime = S3ComputeRuntime(backend='native')
try:
    kernel = runtime.prepare_kernel(source, 'trap_step')
    for _ in range(5):
        try:
            kernel.execute(array('q', [0]), 1, 1, array('q', [0]))
        except KernelTrapError:
            pass
        else:
            raise AssertionError('expected bounds trap')
        result = kernel.execute(array('q', [0, 0]), 2, 1, array('q', [0, 0]))
        assert result.status == 0
    kernel.close()
finally:
    runtime.close()
print('REPEATED_TRAP_RECOVERY_OK')
"""
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "REPEATED_TRAP_RECOVERY_OK" in completed.stdout


def test_native_kernel_nonzero_status_is_reported() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    source = """\
export fn status_step(current: &[i64], width: i64, height: i64, next: &mut [i64]) -> i64:
    return 7
fn main() -> i64:
    return 0
"""
    runtime = S3ComputeRuntime(backend="native")
    try:
        kernel = runtime.prepare_kernel(source, "status_step")
        with pytest.raises(KernelExecutionError) as error:
            kernel.execute(array("q", [0]), 1, 1, array("q", [0]))
        assert error.value.status == 7
        assert kernel.metrics.calls == 0
    finally:
        runtime.close()


@pytest.mark.parametrize("max_instructions", [None, 500_000_000])
def test_256_by_160_grid_passes_at_default_and_experimental_ceilings(
    max_instructions: int | None,
) -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    options = (
        {}
        if max_instructions is None
        else {"max_instructions": max_instructions}
    )
    runtime = S3ComputeRuntime(backend="native", **options)
    try:
        kernel = runtime.prepare_kernel(SOURCE, "conway_step")
        state = array(
            "q",
            [int((index * 37 + 13) % 17 < 6) for index in range(256 * 160)],
        )
        output = array("q", [0]) * len(state)
        result = kernel.execute(state, 256, 160, output)
        assert result.status == 0
        expected_limit = (
            100_000_000 if max_instructions is None else max_instructions
        )
        assert runtime.max_instructions == expected_limit
    finally:
        runtime.close()


def test_compile_cache_reuses_s3_artifacts_and_handle_reset(native_kernels) -> None:
    runtime, conway, _highlife = native_kernels
    before = runtime.compilation_cache_info
    second = runtime.prepare_kernel(SOURCE, "conway_step")
    after = runtime.compilation_cache_info
    assert after.misses == before.misses
    assert after.hits == before.hits + 1
    assert second.preparation.compilation_cache_hit

    first_state = _board(5, 5, {(2, 1), (2, 2), (2, 3)})
    second_state = _board(5, 5, {(1, 1), (2, 1), (1, 2), (2, 2)})
    assert list(_run_one(conway, first_state, 5, 5)) != list(first_state)
    assert _run_one(second, second_state, 5, 5) == second_state
    second.close()


@pytest.mark.parametrize(
    ("input_buffer", "width", "height", "output_buffer", "error"),
    [
        (array("q", [0]), 0, 1, array("q", [0]), ValueError),
        (array("q", [0]), 1, -1, array("q", [0]), ValueError),
        (array("q", [0, 0]), 1, 1, array("q", [0]), ValueError),
        (array("q", [0]), 1, 1, array("q"), ValueError),
        ([0], 1, 1, array("q", [0]), TypeError),
        (array("q", [0]), 1 << 62, 4, array("q", [0]), ValueError),
    ],
)
def test_invalid_dimensions_and_buffers_are_rejected(
    native_kernels, input_buffer, width, height, output_buffer, error
) -> None:
    _runtime, conway, _highlife = native_kernels
    with pytest.raises(error):
        conway.execute(input_buffer, width, height, output_buffer)


def test_aliasing_and_close_are_deterministic(native_kernels) -> None:
    runtime, conway, _highlife = native_kernels
    shared = array("q", [0] * 4)
    with pytest.raises(ValueError, match="must not overlap"):
        conway.execute(shared, 2, 2, shared)

    handle = runtime.prepare_kernel(SOURCE, "conway_step")
    handle.close()
    handle.close()
    with pytest.raises(KernelClosedError):
        handle.execute(array("q", [0]), 1, 1, array("q", [0]))


def test_close_unloads_native_library() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("native library lifecycle requires Linux x86-64")
    runtime = S3ComputeRuntime(backend="native")
    try:
        handle = runtime.prepare_kernel(SOURCE, "conway_step")
        library_path = str(Path(handle._temporary_directory.name) / "kernel.so")
        assert any(
            library_path in row
            for row in Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
        )
        handle.close()
        assert not any(
            library_path in row
            for row in Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
        )
        with pytest.raises(KernelClosedError):
            handle.execute(array("q", [0]), 1, 1, array("q", [0]))
    finally:
        runtime.close()


def test_closed_handles_release_runtime_references_and_native_resources() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("native resource lifecycle requires Linux x86-64")
    runtime = S3ComputeRuntime(backend="native")
    handles = []
    paths = []
    try:
        for _ in range(3):
            handle = runtime.prepare_kernel(SOURCE, "conway_step")
            handles.append(ref(handle))
            library_path = str(Path(handle._temporary_directory.name) / "kernel.so")
            paths.append(library_path)
            handle.close()
            assert handle not in runtime._handles
            assert handle._native_function is None
            assert handle._native_library is None
            assert handle._temporary_directory is None
            assert not Path(library_path).exists()
            del handle
        gc.collect()
        assert len(runtime._handles) == 0
        assert all(handle_ref() is None for handle_ref in handles)
        mapped_paths = Path("/proc/self/maps").read_text(encoding="utf-8")
        assert not any(path in mapped_paths for path in paths)
    finally:
        runtime.close()


def test_execute_and_handle_close_are_synchronized() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    runtime = S3ComputeRuntime(backend="native")
    handle = runtime.prepare_kernel(SOURCE, "conway_step")
    library_path = str(Path(handle._temporary_directory.name) / "kernel.so")
    entered = threading.Event()
    release = threading.Event()
    lock_probe = _CloseAttemptLock(handle._lock)
    handle._native_function = _blocking_native_function(entered, release)
    handle._lock = lock_probe
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            execute_future = executor.submit(
                handle.execute,
                array("q", [0]),
                1,
                1,
                array("q", [0]),
            )
            assert entered.wait(timeout=5)

            def close_handle() -> None:
                lock_probe.watch_current_thread()
                handle.close()

            close_future = executor.submit(close_handle)
            assert lock_probe.attempted.wait(timeout=5)
            assert not close_future.done()
            release.set()
            assert execute_future.result(timeout=5).status == 0
            close_future.result(timeout=5)
        assert handle.closed
        assert not any(
            library_path in row
            for row in Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
        )
    finally:
        release.set()
        runtime.close()


def test_runtime_close_waits_for_active_handle_execution() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    runtime = S3ComputeRuntime(backend="native")
    handle = runtime.prepare_kernel(SOURCE, "conway_step")
    library_path = str(Path(handle._temporary_directory.name) / "kernel.so")
    entered = threading.Event()
    release = threading.Event()
    lock_probe = _CloseAttemptLock(handle._lock)
    handle._native_function = _blocking_native_function(entered, release)
    handle._lock = lock_probe
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            execute_future = executor.submit(
                handle.execute,
                array("q", [0]),
                1,
                1,
                array("q", [0]),
            )
            assert entered.wait(timeout=5)

            def close_runtime() -> None:
                lock_probe.watch_current_thread()
                runtime.close()

            close_future = executor.submit(close_runtime)
            assert lock_probe.attempted.wait(timeout=5)
            assert not close_future.done()
            release.set()
            assert execute_future.result(timeout=5).status == 0
            close_future.result(timeout=5)
        assert runtime._closed
        assert handle.closed
        assert len(runtime._handles) == 0
        assert not any(
            library_path in row
            for row in Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
        )
        with pytest.raises(KernelClosedError):
            runtime.prepare_kernel(SOURCE, "conway_step")
    finally:
        release.set()
        runtime.close()


def test_independent_handles_execute_concurrently() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    runtime = S3ComputeRuntime(backend="native")
    try:
        first = runtime.prepare_kernel(SOURCE, "conway_step")
        second = runtime.prepare_kernel(SOURCE, "conway_step")
        assert first._native_library is not second._native_library
        barrier = threading.Barrier(2)

        def synchronized_call(*arguments):
            barrier.wait(timeout=5)
            trap_flag = ctypes.cast(
                arguments[-1], ctypes.POINTER(ctypes.c_int64)
            )
            trap_flag.contents.value = 0
            return 0

        first._native_function = synchronized_call
        second._native_function = synchronized_call
        with ThreadPoolExecutor(max_workers=2) as executor:
            first_future = executor.submit(
                first.execute,
                array("q", [0]),
                1,
                1,
                array("q", [0]),
            )
            second_future = executor.submit(
                second.execute,
                array("q", [0]),
                1,
                1,
                array("q", [0]),
            )
            assert first_future.result(timeout=10).status == 0
            assert second_future.result(timeout=10).status == 0
    finally:
        runtime.close()


def test_hosted_mode_is_explicit_and_matches_native_contract() -> None:
    runtime = S3ComputeRuntime(backend="hosted")
    try:
        kernel = runtime.prepare_kernel(SOURCE, "conway_step")
        current = _board(5, 5, {(1, 2), (2, 2), (3, 2)})
        output = array("q", [7]) * 27
        result = kernel.execute(current, 5, 5, output)
        assert result.backend == "hosted"
        assert result.copied_bytes == (25 + 27 * 2) * 8
        assert list(output[:25]) == _reference_step(current, 5, 5)
        assert list(output[25:]) == [7, 7]
    finally:
        runtime.close()


def test_native_backend_never_silently_falls_back(monkeypatch) -> None:
    def unavailable(_cls):
        raise RuntimeError("native toolchain unavailable")

    monkeypatch.setattr(
        compute_module.NativeToolchain,
        "detect",
        classmethod(unavailable),
    )
    runtime = S3ComputeRuntime(backend="native")
    try:
        with pytest.raises(RuntimeError, match="native toolchain unavailable"):
            runtime.prepare_kernel(SOURCE, "conway_step")
        assert runtime.backend.value == "native"
    finally:
        runtime.close()


def test_cellular_lab_adapter_double_buffers_and_resets() -> None:
    if not IS_NATIVE_HOST:
        pytest.skip("S3 Compute native tests require Linux x86-64")
    runtime = S3ComputeRuntime(backend="native")
    try:
        adapter = CellularLabAdapter(
            runtime,
            5,
            5,
            _board(5, 5, {(1, 2), (2, 2), (3, 2)}),
        )
        assert adapter.backend == "native"
        assert list(adapter.run(1)) == list(_board(5, 5, {(2, 1), (2, 2), (2, 3)}))
        adapter.reset([0] * 25)
        assert adapter.step().status == 0
        assert list(adapter.snapshot()) == [0] * 25
        adapter.close()
    finally:
        runtime.close()
