"""Small registry and reusable state buffers on top of S3 Compute V1."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from threading import RLock
from typing import Iterable

from .compute import (
    DEFAULT_MAX_CELLS,
    DEFAULT_COMPUTE_MAX_INSTRUCTIONS,
    ComputeBackend,
    ComputeError,
    KernelClosedError,
    KernelExecutionResult,
    KernelHandle,
    KernelMetrics,
    KernelPreparationMetrics,
    S3ComputeRuntime,
)
from .lexer import SyntaxMode
from .optimizer import OptimizationLevel

_I64_MAX = (1 << 63) - 1
_I64_BYTES = 8


@dataclass(frozen=True, slots=True)
class ValueDomain:
    """Inclusive integer range accepted for a kernel's logical state."""

    minimum: int
    maximum: int

    def __post_init__(self) -> None:
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (self.minimum, self.maximum)
        ):
            raise TypeError("value-domain bounds must be integers")
        if self.minimum < -(1 << 63) or self.maximum > _I64_MAX:
            raise ValueError("value-domain bounds must fit the signed i64 ABI")
        if self.minimum > self.maximum:
            raise ValueError("value-domain minimum must not exceed its maximum")


@dataclass(frozen=True, slots=True)
class KernelDefinition:
    """A named S3 entry point and the state contract used by its adapter."""

    name: str
    source: str
    symbol: str
    valid_states: tuple[int, ...] | None = None
    required_height: int | None = None
    halo_cells: int = 0
    mode: SyntaxMode = SyntaxMode.V0_6
    value_domain: ValueDomain | None = None
    halo_rows: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError("kernel name must be a valid identifier")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("kernel source must be non-empty S3 source")
        if not isinstance(self.symbol, str) or not self.symbol.isidentifier():
            raise ValueError("kernel symbol must be a valid identifier")
        if self.value_domain is not None and not isinstance(self.value_domain, ValueDomain):
            raise TypeError("value_domain must be a ValueDomain")
        if self.valid_states is None and self.value_domain is None:
            object.__setattr__(self, "valid_states", (0, 1))
        elif self.valid_states is not None:
            if not isinstance(self.valid_states, tuple) or not self.valid_states:
                raise ValueError("valid_states must be a non-empty tuple of integers")
            if any(
                isinstance(state, bool) or not isinstance(state, int)
                for state in self.valid_states
            ):
                raise TypeError("valid states must be integers")
            if len(set(self.valid_states)) != len(self.valid_states):
                raise ValueError("valid states must be unique")
        if self.value_domain is not None and self.valid_states is not None:
            raise ValueError("use either valid_states or value_domain, not both")
        if self.required_height is not None and (
            isinstance(self.required_height, bool)
            or not isinstance(self.required_height, int)
            or self.required_height <= 0
        ):
            raise ValueError("required_height must be a positive integer")
        if (
            isinstance(self.halo_cells, bool)
            or not isinstance(self.halo_cells, int)
            or self.halo_cells < 0
        ):
            raise ValueError("halo_cells must be a non-negative integer")
        if (
            isinstance(self.halo_rows, bool)
            or not isinstance(self.halo_rows, int)
            or self.halo_rows < 0
        ):
            raise ValueError("halo_rows must be a non-negative integer")
        if not isinstance(self.mode, SyntaxMode):
            raise TypeError("mode must be a SyntaxMode")


class S3ComputeToolkit:
    """Explicit kernel registry with one persistent handle and buffers per name."""

    def __init__(
        self,
        runtime: S3ComputeRuntime | None = None,
        *,
        backend: ComputeBackend | str = ComputeBackend.NATIVE,
        optimization: OptimizationLevel | str = OptimizationLevel.O1,
        max_cells: int = DEFAULT_MAX_CELLS,
        max_instructions: int = DEFAULT_COMPUTE_MAX_INSTRUCTIONS,
    ) -> None:
        self._owns_runtime = runtime is None
        self.runtime = runtime or S3ComputeRuntime(
            backend=backend,
            optimization=optimization,
            max_cells=max_cells,
            max_instructions=max_instructions,
        )
        self._definitions: dict[str, KernelDefinition] = {}
        self._prepared: dict[str, PreparedS3Kernel] = {}
        self._closed = False
        self._lock = RLock()

    @property
    def available(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._definitions))

    @property
    def prepared(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(
                sorted(name for name, kernel in self._prepared.items() if not kernel.closed)
            )

    def register(self, definition: KernelDefinition) -> None:
        if not isinstance(definition, KernelDefinition):
            raise TypeError("definition must be a KernelDefinition")
        with self._lock:
            self._ensure_open()
            if definition.name in self._definitions:
                raise ValueError(f"kernel '{definition.name}' is already registered")
            self._definitions[definition.name] = definition

    def definition(self, name: str) -> KernelDefinition:
        """Return a registered definition for inspection and integration."""

        with self._lock:
            self._ensure_open()
            try:
                return self._definitions[name]
            except KeyError as error:
                raise KeyError(f"kernel '{name}' is not registered") from error

    def prepare(
        self,
        name: str,
        width: int,
        height: int,
        initial_state: Iterable[int] | None = None,
    ) -> PreparedS3Kernel:
        """Select a registered kernel and prepare it once for this grid size."""

        with self._lock:
            self._ensure_open()
            definition = self._definitions.get(name)
            if definition is None:
                raise KeyError(f"kernel '{name}' is not registered")
            current = self._prepared.get(name)
            if current is not None and not current.closed:
                if (current.width, current.height) != (width, height):
                    raise ValueError(
                        f"kernel '{name}' is already prepared for "
                        f"{current.width}x{current.height}; call resize() first"
                    )
                if initial_state is not None:
                    current.reset(initial_state)
                return current

            logical_count, physical_width, physical_height, physical_count = _validate_dimensions(
                width,
                height,
                definition,
                max_cells=self.runtime.max_cells,
            )
            values = _validate_state(
                initial_state if initial_state is not None else (0 for _ in range(logical_count)),
                expected=logical_count,
                valid_states=definition.valid_states,
                value_domain=definition.value_domain,
            )
            current_buffer = _pack_state(
                values,
                width=width,
                height=height,
                physical_width=physical_width,
                halo_cells=definition.halo_cells,
                halo_rows=definition.halo_rows,
            )
            next_buffer = array("q", [0]) * physical_count
            handle = self.runtime.prepare_kernel(
                definition.source,
                definition.symbol,
                mode=definition.mode,
            )
            prepared = PreparedS3Kernel(
                name=name,
                definition=definition,
                handle=handle,
                width=width,
                height=height,
                physical_width=physical_width,
                physical_height=physical_height,
                current=current_buffer,
                next_state=next_buffer,
                logical_count=logical_count,
                max_cells=self.runtime.max_cells,
            )
            self._prepared[name] = prepared
            return prepared

    def release(self, name: str) -> None:
        """Close and forget one prepared kernel while retaining its definition."""

        with self._lock:
            kernel = self._prepared.pop(name, None)
        if kernel is not None:
            kernel.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            prepared = tuple(self._prepared.values())
            self._prepared.clear()
        try:
            for kernel in prepared:
                kernel.close()
        finally:
            if self._owns_runtime:
                self.runtime.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise KernelClosedError("compute toolkit is closed")

    def __enter__(self) -> S3ComputeToolkit:
        with self._lock:
            self._ensure_open()
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()


class PreparedS3Kernel:
    """One selected kernel with private, reusable input/output buffers."""

    def __init__(
        self,
        *,
        name: str,
        definition: KernelDefinition,
        handle: KernelHandle,
        width: int,
        height: int,
        physical_width: int,
        physical_height: int,
        current: array,
        next_state: array,
        logical_count: int,
        max_cells: int,
    ) -> None:
        self.name = name
        self.definition = definition
        self.handle = handle
        self.width = width
        self.height = height
        self.physical_width = physical_width
        self.physical_height = physical_height
        self._current = current
        self._next = next_state
        self._logical_count = logical_count
        self._max_cells = max_cells
        self._generation = 0
        self._closed = False
        self._last_execution: KernelExecutionResult | None = None
        self._last_error: str | None = None
        self._lock = RLock()

    @property
    def closed(self) -> bool:
        return self._closed or self.handle.closed

    @property
    def backend(self) -> str:
        return self.handle.backend.value

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def preparation(self) -> KernelPreparationMetrics:
        return self.handle.preparation

    @property
    def metrics(self) -> KernelMetrics:
        return self.handle.metrics

    @property
    def last_execution(self) -> KernelExecutionResult | None:
        with self._lock:
            return self._last_execution

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def buffer_bytes(self) -> int:
        return (len(self._current) + len(self._next)) * _I64_BYTES

    def step(self) -> KernelExecutionResult:
        """Execute one complete generation and swap the private buffers."""

        with self._lock:
            self._ensure_open()
            self._last_execution = None
            try:
                result = self.handle.execute(
                    self._current,
                    self.physical_width,
                    self.physical_height,
                    self._next,
                )
            except ComputeError as error:
                self._last_error = f"{type(error).__name__}: {error}"
                raise
            self._current, self._next = self._next, self._current
            self._generation += 1
            self._last_execution = result
            self._last_error = None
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
        values = _validate_state(
            state,
            expected=self._logical_count,
            valid_states=self.definition.valid_states,
            value_domain=self.definition.value_domain,
        )
        with self._lock:
            self._ensure_open()
            self._current = _pack_state(
                values,
                width=self.width,
                height=self.height,
                physical_width=self.physical_width,
                halo_cells=self.definition.halo_cells,
                halo_rows=self.definition.halo_rows,
            )
            for index in range(len(self._next)):
                self._next[index] = 0
            self._generation = 0
            self._last_execution = None
            self._last_error = None

    def resize(
        self,
        width: int,
        height: int,
        initial_state: Iterable[int] | None = None,
    ) -> None:
        logical_count, physical_width, physical_height, physical_count = _validate_dimensions(
            width,
            height,
            self.definition,
            max_cells=self._max_cells,
        )
        values = _validate_state(
            initial_state if initial_state is not None else (0 for _ in range(logical_count)),
            expected=logical_count,
            valid_states=self.definition.valid_states,
            value_domain=self.definition.value_domain,
        )
        current = _pack_state(
            values,
            width=width,
            height=height,
            physical_width=physical_width,
            halo_cells=self.definition.halo_cells,
            halo_rows=self.definition.halo_rows,
        )
        next_state = array("q", [0]) * physical_count
        with self._lock:
            self._ensure_open()
            self.width = width
            self.height = height
            self.physical_width = physical_width
            self.physical_height = physical_height
            self._logical_count = logical_count
            self._current = current
            self._next = next_state
            self._generation = 0
            self._last_execution = None
            self._last_error = None

    def snapshot(self) -> array:
        with self._lock:
            self._ensure_open()
            result = array("q")
            for row in range(self.height):
                start = (
                    (row + self.definition.halo_rows) * self.physical_width
                    + self.definition.halo_cells
                )
                result.extend(self._current[start : start + self.width])
            return result

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self.handle.close()
            finally:
                self._current = array("q")
                self._next = array("q")

    def _ensure_open(self) -> None:
        if self.closed:
            raise KernelClosedError(f"prepared kernel '{self.name}' is closed")

    def __enter__(self) -> PreparedS3Kernel:
        with self._lock:
            self._ensure_open()
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()


def _validate_dimensions(
    width: int,
    height: int,
    definition: KernelDefinition,
    *,
    max_cells: int,
) -> tuple[int, int, int, int]:
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (width, height)):
        raise TypeError("grid dimensions must be integers")
    if width <= 0 or height <= 0:
        raise ValueError("grid dimensions must be positive")
    if definition.required_height is not None and height != definition.required_height:
        raise ValueError(
            f"kernel '{definition.name}' requires height={definition.required_height}"
        )
    if width > _I64_MAX // height:
        raise ValueError("grid dimensions overflow the i64 ABI")
    logical_count = width * height
    physical_width = width + definition.halo_cells * 2
    physical_height = height + definition.halo_rows * 2
    if physical_width > _I64_MAX // physical_height:
        raise ValueError("physical grid dimensions overflow the i64 ABI")
    physical_count = physical_width * physical_height
    if physical_count > max_cells:
        raise ValueError(f"grid exceeds configured limit of {max_cells} cells")
    return logical_count, physical_width, physical_height, physical_count


def _validate_state(
    state: Iterable[int],
    *,
    expected: int,
    valid_states: tuple[int, ...] | None,
    value_domain: ValueDomain | None = None,
) -> list[int]:
    values = list(state)
    if len(values) != expected:
        raise ValueError(f"state length must equal width * height ({expected})")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise TypeError("state values must be integers")
    if value_domain is not None:
        if any(
            value < value_domain.minimum or value > value_domain.maximum
            for value in values
        ):
            raise ValueError(
                "state values must be in the inclusive integer domain "
                f"[{value_domain.minimum}, {value_domain.maximum}]"
            )
    else:
        assert valid_states is not None
        allowed = set(valid_states)
        if any(value not in allowed for value in values):
            raise ValueError(f"states must be integers encoded in {valid_states}")
    return values


def _pack_state(
    values: list[int],
    *,
    width: int,
    height: int,
    physical_width: int,
    halo_cells: int,
    halo_rows: int,
) -> array:
    physical_height = height + halo_rows * 2
    physical = array("q", [0]) * (physical_width * physical_height)
    row_values = array("q", values)
    for row in range(height):
        start = (row + halo_rows) * physical_width + halo_cells
        physical[start : start + width] = row_values[row * width : (row + 1) * width]
    return physical
