"""Small adapter contract for applications such as the S3 Cellular Lab.

The original Cellular Lab source is not present in this checkout. This module
provides a reusable grid adapter for its future integration without claiming a
change to the unavailable visual application.
"""

from __future__ import annotations

from array import array
from pathlib import Path
from typing import Iterable

from bootstrap.s3.compute import KernelExecutionResult, KernelHandle, S3ComputeRuntime


CELLULAR_LAB_UI_INTEGRATION = "BLOCKED_SOURCE_UNAVAILABLE"
_KERNEL_SOURCE = Path(__file__).with_name("conway.s3")
_RULE_SYMBOLS = {"conway": "conway_step", "highlife": "highlife_step"}


def read_kernel_source() -> str:
    """Load the checked-in S3 grid kernels for a runtime preparation call."""

    return _KERNEL_SOURCE.read_text(encoding="utf-8")


class CellularLabAdapter:
    """Persistent double-buffer adapter for finite-boundary integer grids."""

    def __init__(
        self,
        runtime: S3ComputeRuntime,
        width: int,
        height: int,
        initial_state: Iterable[int],
        *,
        rule: str = "conway",
    ) -> None:
        if rule not in _RULE_SYMBOLS:
            raise ValueError("rule must be 'conway' or 'highlife'")
        self.width = width
        self.height = height
        self._max_cells = runtime.max_cells
        state = _checked_state(initial_state, width, height, self._max_cells)
        self._current = array("q", state)
        self._next = array("q", [0]) * len(state)
        self._kernel: KernelHandle = runtime.prepare_kernel(
            read_kernel_source(), _RULE_SYMBOLS[rule]
        )
        self.rule = rule
        self.last_execution: KernelExecutionResult | None = None

    @property
    def backend(self) -> str:
        return self._kernel.backend.value

    @property
    def kernel(self) -> KernelHandle:
        return self._kernel

    def snapshot(self) -> array:
        """Return a detached copy of the current grid for rendering or export."""

        return array("q", self._current)

    def step(self) -> KernelExecutionResult:
        result = self._kernel.execute(
            self._current, self.width, self.height, self._next
        )
        self._current, self._next = self._next, self._current
        self.last_execution = result
        return result

    def run(self, generations: int) -> array:
        if isinstance(generations, bool) or not isinstance(generations, int):
            raise TypeError("generations must be an integer")
        if generations < 0:
            raise ValueError("generations must be non-negative")
        for _ in range(generations):
            self.step()
        return self.snapshot()

    def reset(self, state: Iterable[int]) -> None:
        checked = _checked_state(state, self.width, self.height, self._max_cells)
        self._current[:] = array("q", checked)
        self._next[:] = array("q", [0]) * len(checked)
        self.last_execution = None

    def close(self) -> None:
        self._kernel.close()

    def __enter__(self) -> "CellularLabAdapter":
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()


def _checked_state(
    state: Iterable[int], width: int, height: int, max_cells: int
) -> list[int]:
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (width, height)):
        raise TypeError("grid dimensions must be integers")
    if width <= 0 or height <= 0:
        raise ValueError("grid dimensions must be positive")
    if width > ((1 << 63) - 1) // height:
        raise ValueError("grid dimensions overflow the i64 ABI")
    expected = width * height
    if expected > max_cells:
        raise ValueError(f"grid exceeds configured limit of {max_cells} cells")
    values = list(state)
    if len(values) != expected:
        raise ValueError("initial state length must equal width * height")
    if any(isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1) for value in values):
        raise ValueError("cell states must be integers encoded as 0 or 1")
    return values
