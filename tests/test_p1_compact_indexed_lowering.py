from __future__ import annotations

import re

from bootstrap.s3.backends.x86_64 import generate_native_assembly
from bootstrap.s3.parser import SyntaxMode
from bootstrap.s3.pipeline import compile_source


def _native(source: str) -> str:
    return generate_native_assembly(
        compile_source(source, mode=SyntaxMode.V0_6).assembly
    )


def _assert_one_unsigned_slice_bounds_check(native: str, function_name: str) -> None:
    # Physical registers are chosen by allocation; the invariant is a single
    # unsigned upper-bound comparison leading directly to a bounds trap.
    body = native.split(f"s3_{function_name}:\n", 1)[1].split("\n.globl", 1)[0]
    checks = re.findall(
        r"(?m)^    cmp r[a-z0-9]+, r[a-z0-9]+\n    jae \.L__s3_failure_site_\d+",
        body,
    )
    assert len(checks) == 1
    assert not re.search(r"(?m)^    (?:jl|jge) \.L__s3_failure_site_", body)


def test_slice_index_uses_one_unsigned_upper_bound_branch() -> None:
    native = _native(
        """
fn read(xs: &[i64], index: i64) -> i64:
    return xs[index]
fn main() -> i64:
    values: i64[2] = [1, 2]
    return read(&values, 1)
"""
    )

    _assert_one_unsigned_slice_bounds_check(native, "read")


def test_static_array_index_uses_direct_constant_upper_bound_branch() -> None:
    native = _native(
        """
fn pick(index: i64) -> i64:
    values: i64[2] = [1, 2]
    return values[index]
fn main() -> i64:
    return pick(1)
"""
    )

    body = native.split("s3_pick:\n", 1)[1].split("\n.globl", 1)[0]
    assert re.search(
        r"(?m)^    cmp r(?:ax|cx|dx|bx|si|di|8|9|1[0-5]), 2\n    jae \.L__s3_failure_site_\d+",
        body,
    )
    assert "cmp rax, 0" not in body
    assert "jge .L__s3_failure_site" not in body


def test_mutable_slice_store_shares_the_compact_bounds_shape() -> None:
    native = _native(
        """
fn write(xs: &mut [i64], index: i64) -> trit:
    xs[index] = 7
    return -1
fn main() -> trit:
    values: i64[2] = [1, 2]
    return write(&mut values, 1)
"""
    )

    _assert_one_unsigned_slice_bounds_check(native, "write")
