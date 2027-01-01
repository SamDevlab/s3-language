"""V15 proof boundary: repeated checked slice reads only, no guard bypass."""
from __future__ import annotations
from dataclasses import replace
import ctypes
import platform
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import pytest

from bootstrap.s3.assembly import AssemblyOpcode
from bootstrap.s3.backends.x86_64 import X8664Backend,generate_ffi_assembly
from bootstrap.s3.backends.x86_64.slice_bounds_reuse_v15 import (
    reuse_proven_slice_load_bounds_v15,
)
from bootstrap.s3.pipeline import compile_source,OptimizationLevel


DOUBLE="""export fn twice(xs: &[i64], index: i64) -> i64:
    return xs[index] + xs[index]
fn main() -> i64:
    return 0
"""
LOOP="""export fn loop_dup(xs: &[i64], count: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < count:
        acc = acc + xs[i] + xs[i]
        i = i + 1
    return acc
fn main() -> i64:
    return 0
"""
STORE="""export fn after_write(xs: &mut [i64], index: i64) -> i64:
    mut first: i64 = xs[index]
    xs[index] = first + 1
    return xs[index]
fn main() -> i64:
    return 0
"""
TWO_INDEXES="""export fn two_indices(xs: &[i64], a: i64, b: i64) -> i64:
    return xs[a] + xs[b]
fn main() -> i64:
    return 0
"""
TWO_SLICES="""export fn two_slices(xs: &[i64], ys: &[i64], i: i64) -> i64:
    return xs[i] + ys[i]
fn main() -> i64:
    return 0
"""


def compile_asm(src:str):
    return compile_source(src,optimization=OptimizationLevel.O1,
                          predictive_exact=False).require_ordinary_artifacts()[1]


def load_sites(fn):
    return [
        (block.label,i,ins)
        for block in fn.blocks for i,ins in enumerate(block.instructions)
        if ins.opcode is AssemblyOpcode.TSLOAD
    ]


def test_optin_reuses_only_the_second_checked_load():
    asm=compile_asm(DOUBLE)
    fn=next(x for x in asm.functions if x.name=="twice")
    result,stats=reuse_proven_slice_load_bounds_v15(fn)
    assert len(load_sites(fn))==len(load_sites(result))==2
    assert [x.bounds_proven for _,_,x in load_sites(fn)]==[False,False]
    assert [x.bounds_proven for _,_,x in load_sites(result)]==[False,True]
    assert stats.reused_checks==1
    assert stats.original_checked_loads==1
    again,repeat=reuse_proven_slice_load_bounds_v15(result)
    assert again==result
    assert repeat.reused_checks==0


@pytest.mark.parametrize("source", [STORE,TWO_INDEXES,TWO_SLICES])
def test_memory_barriers_or_unmatched_inputs_fail_closed(source):
    fn=next(x for x in compile_asm(source).functions if x.name!="main")
    updated,stats=reuse_proven_slice_load_bounds_v15(fn)
    assert stats.reused_checks==0
    assert len(load_sites(updated))==len(load_sites(fn))


def test_hp03_already_proven_load_cannot_witness_new_check():
    program=compile_asm(LOOP)
    prepared,_=X8664Backend.scientific()._apply_hp_passes(program)
    fn=next(x for x in prepared.functions if x.name=="loop_dup")
    assert any(x.bounds_proven for _,_,x in load_sites(fn))
    out,stats=reuse_proven_slice_load_bounds_v15(fn)
    assert stats.reused_checks==0
    assert stats.skipped_due_to_existing_hp03_fast_path
    assert out is fn
    before=load_sites(fn)
    after=load_sites(out)
    assert before==after


def test_native_default_is_unchanged_and_flag_is_strict_bool():
    with pytest.raises(TypeError,match="must be a bool"):
        X8664Backend(experimental_slice_bounds_reuse_v15="true")
    asm=compile_asm(DOUBLE)
    baseline=generate_ffi_assembly(asm)
    opted=generate_ffi_assembly(
        asm,experimental_slice_bounds_reuse_v15=True,
    )
    assert opted!=baseline
    assert generate_ffi_assembly(asm)==baseline
    assert opted.count("jae .L__s3_failure_site_") < baseline.count(
        "jae .L__s3_failure_site_"
    )


@pytest.mark.skipif(platform.system()!="Linux",reason="Linux ELF x86 required")
def test_real_native_ffi_valid_outputs_and_oob_traps():
    program=compile_asm(DOUBLE)
    with tempfile.TemporaryDirectory(prefix="s3_v15_slice_") as temp:
        paths=[]
        for enabled in (False,True):
            backend=X8664Backend(
                enable_hp03=False,experimental_slice_bounds_reuse_v15=enabled,
                max_instructions=5_000_000,
            )
            src=backend._generate_ffi(program)
            assembly=Path(temp)/f"test_{enabled}.s"
            library=Path(temp)/f"test_{enabled}.so"
            assembly.write_text(src,encoding="utf-8")
            subprocess.run(
                ["gcc","-shared","-fPIC",str(assembly),"-o",str(library)],
                check=True,capture_output=True,timeout=45,
            )
            paths.append(library)
        values=(ctypes.c_int64*7)(1,2,3,5,8,13,21)
        for path in paths:
            lib=ctypes.CDLL(str(path))
            fn=lib.twice
            fn.argtypes=[
                ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.c_int64
            ]
            fn.restype=ctypes.c_int64
            for idx in range(7):
                assert fn(values,7,idx)==2*values[idx]
            for bad_idx in (-1,7,9):
                script=(
                    "import ctypes,sys;"
                    "lib=ctypes.CDLL(sys.argv[1]);"
                    "fn=lib.twice;"
                    "fn.argtypes=[ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.c_int64];"
                    "fn.restype=ctypes.c_int64;"
                    "arr=(ctypes.c_int64*7)(1,2,3,5,8,13,21);"
                    "fn(arr,7,int(sys.argv[2]));"
                    "print('UNEXPECTED_SUCCESS')"
                )
                result=subprocess.run(
                    [sys.executable,"-c",script,str(path),str(bad_idx)],
                    capture_output=True,text=True,timeout=15,
                )
                assert result.returncode!=0
                assert "UNEXPECTED_SUCCESS" not in result.stdout


@pytest.mark.skipif(platform.system()!="Linux",reason="Linux ELF x86 required")
def test_native_loop_with_mutable_index_still_correct():
    program=compile_asm(LOOP)
    with tempfile.TemporaryDirectory(prefix="s3_v15_loop_") as temp:
        libs=[]
        for enabled in (False,True):
            asm=X8664Backend(
                register_allocation=True,
                enable_hp03=False,
                max_instructions=5_000_000,
                instruction_budget_mode="loop-hybrid",
                experimental_slice_bounds_reuse_v15=enabled,
            )._generate_ffi(program)
            src=Path(temp)/f"loop_{enabled}.s"
            output=Path(temp)/f"loop_{enabled}.so"
            src.write_text(asm)
            subprocess.run(
                ["gcc","-shared","-fPIC",str(src),"-o",str(output)],
                check=True,capture_output=True,timeout=45,
            )
            libs.append(ctypes.CDLL(str(output)))
        rng=random.Random(15112026)
        data=[rng.randrange(0,64) for _ in range(64)]
        buff=(ctypes.c_int64*64)(*data)
        for lib in libs:
            fn=lib.loop_dup
            fn.argtypes=[
                ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.c_int64
            ]
            fn.restype=ctypes.c_int64
            for count in (0,1,4,16,32,63,64):
                assert fn(buff,64,count)==2*sum(data[:count])
