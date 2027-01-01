"""V17 guarded dynamic-width stencil: CFG edge dominance + exact native traps."""
from __future__ import annotations

import ctypes
from dataclasses import replace
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile

import pytest

from bootstrap.s3.assembly import AssemblyOpcode
from bootstrap.s3.backends.x86_64 import X8664Backend, generate_ffi_assembly
from bootstrap.s3.backends.x86_64.dynamic_interval_v17 import (
    prove_dynamic_intervals_v17,
)
from bootstrap.s3.pipeline import compile_source, OptimizationLevel


def guarded_source(guard_value: int = 3) -> str:
    # Fast and fallback branches perform EXACTLY the same operations
    # so invalid widths/traps are not hidden by this application guard.
    src=f"""export fn neighbors(xs: &[i64], width: i64, base: i64) -> i64:
    match (width >= {guard_value}):
        -1:
            mut twice: i64 = width + width
            mut upper: i64 = twice + 2
            mut i1: i64 = base + 1
            mut i2: i64 = base + 2
            mut i3: i64 = base + width
            mut i4: i64 = i3 + 2
            mut i5: i64 = base + twice
            mut i6: i64 = i5 + 1
            mut i7: i64 = base + upper
            return xs[base] + xs[i7] + xs[i1] + xs[i2] + xs[i3] + xs[i4] + xs[i5] + xs[i6]
        else:
            mut twice_slow: i64 = width + width
            mut upper_slow: i64 = twice_slow + 2
            mut j1: i64 = base + 1
            mut j2: i64 = base + 2
            mut j3: i64 = base + width
            mut j4: i64 = j3 + 2
            mut j5: i64 = base + twice_slow
            mut j6: i64 = j5 + 1
            mut j7: i64 = base + upper_slow
            return xs[base] + xs[j7] + xs[j1] + xs[j2] + xs[j3] + xs[j4] + xs[j5] + xs[j6]
fn main() -> i64:
    return 0
"""
    return src


def compile_program(src: str, optimization=OptimizationLevel.O1):
    return compile_source(
        src,optimization=optimization,predictive_exact=False
    ).require_ordinary_artifacts()[1]


def checked_sites(fn):
    return [
        (block.label,i,ins)
        for block in fn.blocks for i,ins in enumerate(block.instructions)
        if ins.opcode is AssemblyOpcode.TSLOAD
    ]


def test_guarded_dynamic_width_eliminates_six_checks_only_on_true_path():
    fn=next(x for x in compile_program(guarded_source()).functions
            if x.name=="neighbors")
    transformed,stats=prove_dynamic_intervals_v17(fn)
    assert stats.proven_interior_loads==6
    assert stats.candidate_checked_loads==2
    assert stats.rejected_blocks_without_dominating_guard>=1
    assert len(stats.witnesses)==6
    fast=[x for label,_,x in checked_sites(transformed)
          if label.startswith("switch_negative")]
    fallback=[x for label,_,x in checked_sites(transformed)
              if label.startswith("switch_neutral")]
    assert len(fast)==len(fallback)==8
    assert [x.bounds_proven for x in fast]==[False,False]+[True]*6
    assert all(not x.bounds_proven for x in fallback)
    fn_blocks={b.label:b for b in fn.blocks}
    for witness in stats.witnesses:
        block=fn_blocks[witness.block]
        assert (
            0<=witness.lower_site<witness.eliminated_site
            and 0<=witness.upper_site<witness.eliminated_site
        )
        assert block.instructions[witness.lower_site].opcode is AssemblyOpcode.TSLOAD
        assert block.instructions[witness.upper_site].opcode is AssemblyOpcode.TSLOAD
        assert not block.instructions[witness.lower_site].bounds_proven
        assert not block.instructions[witness.upper_site].bounds_proven
        assert witness.guarded_width_register==2
        assert witness.guarded_true_edge==("entry","switch_negative_4")
        assert witness.lower_dynamic==(0,0)
        assert witness.upper_dynamic==(2,2)
    again,second=prove_dynamic_intervals_v17(transformed)
    assert again is transformed
    assert second.proven_interior_loads==0


def test_unproven_guard_constant_fails_closed():
    fn=next(x for x in compile_program(guarded_source(2)).functions
            if x.name=="neighbors")
    same,stats=prove_dynamic_intervals_v17(fn)
    assert same is fn
    assert stats.proven_interior_loads==0


def test_true_edge_must_dominate_candidate():
    fn=next(x for x in compile_program(guarded_source()).functions
            if x.name=="neighbors")
    # Add a path from the *false* branch to the fast block. Removing
    # the true guard edge no longer disconnects the fast block.
    blocks=[]
    for b in fn.blocks:
        if b.label.startswith("switch_neutral"):
            blocks.append(replace(
                b,instructions=(
                    replace(b.instructions[0],
                            opcode=AssemblyOpcode.TJMP,
                            registers=(),immediate=None,
                            labels=("switch_negative_4",)),
                )
            ))
        else:
            blocks.append(b)
    bad=replace(fn,blocks=tuple(blocks))
    same,stats=prove_dynamic_intervals_v17(bad)
    assert stats.proven_interior_loads==0
    assert same is bad


def test_guarded_width_stays_in_s3_native_ir_without_name_matching():
    fn=next(x for x in compile_program(
        guarded_source().replace("neighbors(","new_algorithm_name(")
    ).functions if x.name=="new_algorithm_name")
    _,stats=prove_dynamic_intervals_v17(fn)
    assert stats.proven_interior_loads==6


def test_optin_default_off_and_reject_non_boolean():
    with pytest.raises(TypeError,match="must be a bool"):
        X8664Backend(experimental_dynamic_interval_v17="true")
    program=compile_program(guarded_source())
    base=generate_ffi_assembly(program)
    on=generate_ffi_assembly(
        program,experimental_dynamic_interval_v17=True,
    )
    assert base==generate_ffi_assembly(program)
    assert on!=base
    assert base.count("jae .L__s3_failure_site_")-on.count(
        "jae .L__s3_failure_site_"
    )==6


def _compile_native(td:Path,program,flag:bool):
    asm=X8664Backend(
        register_allocation=True,enable_hp03=False,
        max_instructions=10_000_000,
        experimental_dynamic_interval_v17=flag,
    )._generate_ffi(program)
    src=td/f"v17_{flag}.s"
    dll=td/f"v17_{flag}.so"
    src.write_text(asm,encoding="utf-8")
    subprocess.run(
        ["gcc","-shared","-fPIC",str(src),"-o",str(dll)],
        check=True,capture_output=True,text=True,timeout=90,
    )
    return dll,asm


@pytest.mark.skipif(platform.system()!="Linux",reason="Linux ELF required")
def test_native_dynamic_width_parity_and_failure_output():
    program=compile_program(guarded_source())
    with tempfile.TemporaryDirectory(prefix="s3_v17_native_") as path:
        td=Path(path)
        variants=[_compile_native(td,program,flag)[0]
                  for flag in (False,True)]
        rng=random.Random(17002026)
        arr=[rng.randrange(0,11) for _ in range(500)]
        data=(ctypes.c_int64*len(arr))(*arr)
        for dll in variants:
            fn=ctypes.CDLL(str(dll)).neighbors
            fn.argtypes=[
                ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,
                ctypes.c_int64,ctypes.c_int64,
            ]
            fn.restype=ctypes.c_int64
            for width in (3,4,5,8,16,31,64):
                offsets=(0,1,2,width,width+2,2*width,
                         2*width+1,2*width+2)
                for base in (0,1,37,100,499-(2*width+2)):
                    assert fn(data,len(arr),width,base)==sum(
                        arr[base+j] for j in offsets
                    )
        script=(
            "import ctypes,sys;"
            "lib=ctypes.CDLL(sys.argv[1]);"
            "f=lib.neighbors;"
            "f.argtypes=[ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.c_int64,ctypes.c_int64];"
            "f.restype=ctypes.c_int64;"
            "a=(ctypes.c_int64*500)(*([1]*500));"
            "f(a,int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]));"
            "print('INVALID_SUCCESS')"
        )
        for length,width,base in (
            (500,3,-1),(500,5,498),(0,3,0),
            (500,-1,0),(500,2,-1),(500,1,-1),
            (500,3,(1<<63)-1),
            (500,(1<<62),0),
            (500,(1<<63)-1,0),
            (500,3,-(1<<63)),
        ):
            outputs=[]
            for dll in variants:
                r=subprocess.run(
                    [sys.executable,"-c",script,str(dll),
                     str(length),str(width),str(base)],
                    capture_output=True,text=True,timeout=20,
                )
                assert r.returncode!=0
                assert "INVALID_SUCCESS" not in r.stdout
                assert ("overflow" in (r.stdout+r.stderr).lower()
                        or "bounds" in (r.stdout+r.stderr).lower())
                outputs.append((r.returncode,r.stdout,r.stderr))
            assert outputs[0]==outputs[1],(width,base,outputs)


def dynamic_stencil_source() -> str:
    return """export fn stencil(xs: &[i64], w: i64, h: i64) -> i64:
    match (w >= 3):
        -1:
            mut y: i64 = 1
            mut total: i64 = 0
            mut limit_y: i64 = h - 1
            mut limit_x: i64 = w - 1
            while y < limit_y:
                mut x: i64 = 1
                while x < limit_x:
                    mut yp: i64 = y - 1
                    mut row: i64 = yp * w
                    mut xp: i64 = x - 1
                    mut base: i64 = row + xp
                    mut twice: i64 = w + w
                    mut upper: i64 = twice + 2
                    mut i1: i64 = base + 1
                    mut i2: i64 = base + 2
                    mut i3: i64 = base + w
                    mut i4: i64 = i3 + 2
                    mut i5: i64 = base + twice
                    mut i6: i64 = i5 + 1
                    mut i7: i64 = base + upper
                    total = total + xs[base] + xs[i7] + xs[i1] + xs[i2] + xs[i3] + xs[i4] + xs[i5] + xs[i6]
                    x = x + 1
                y = y + 1
            return total
        else:
            return 0
fn main() -> i64:
    return 0
"""


def reference_stencil(data:list[int],w:int,h:int)->int:
    if w<3:
        return 0
    result=0
    for y in range(1,h-1):
        for x in range(1,w-1):
            idx=(y-1)*w+(x-1)
            result+=sum(data[idx+j] for j in (
                0,1,2,w,w+2,2*w,2*w+1,2*w+2,
            ))
    return result


def test_dynamic_induction_loop_guard_dominates_slice_loads():
    fn=next(
        x for x in compile_program(dynamic_stencil_source()).functions
        if x.name=="stencil"
    )
    changed,stats=prove_dynamic_intervals_v17(fn)
    assert stats.proven_interior_loads==6
    assert stats.candidate_checked_loads==2
    assert len(stats.witnesses)==6
    assert all(
        "while_body" in proof.block
        and proof.guarded_true_edge[0]=="entry"
        for proof in stats.witnesses
    )
    assert sum(
        ins.bounds_proven
        for _,_,ins in checked_sites(changed)
    )==6


def test_hp03_fast_clone_is_protected():
    fn=next(x for x in compile_program(guarded_source()).functions
            if x.name=="neighbors")
    blocks=[]
    for b in fn.blocks:
        if b.label.startswith("switch_negative"):
            insns=list(b.instructions)
            first=next(i for i,x in enumerate(insns) if x.opcode is AssemblyOpcode.TSLOAD)
            insns[first]=replace(insns[first],bounds_proven=True)
            blocks.append(replace(
                b,label=b.label+"__fast_mock",instructions=tuple(insns)
            ))
        else:
            blocks.append(b)
    synthetic=replace(fn,blocks=tuple(blocks))
    same,stats=prove_dynamic_intervals_v17(synthetic)
    assert same is synthetic
    assert stats.hp03_skip


@pytest.mark.skipif(platform.system()!="Linux",reason="Linux ELF required")
def test_nested_native_stencil_parity_and_failure_order():
    program=compile_program(dynamic_stencil_source())
    with tempfile.TemporaryDirectory(prefix="s3_v17_nested_") as path:
        td=Path(path)
        libs=[_compile_native(td,program,flag)[0] for flag in (False,True)]
        rng=random.Random(20261117)
        for lib in libs:
            function=ctypes.CDLL(str(lib)).stencil
            function.argtypes=[
                ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,
                ctypes.c_int64,ctypes.c_int64,
            ]
            function.restype=ctypes.c_int64
            for w,h in ((3,3),(3,16),(5,4),(8,16),(16,32),(31,32),(64,32)):
                values=[rng.randrange(0,11) for _ in range(w*h)]
                buffer=(ctypes.c_int64*len(values))(*values)
                assert function(buffer,len(values),w,h)==reference_stencil(
                    values,w,h
                )
            dummy=(ctypes.c_int64*1)(7)
            assert function(dummy,1,2,1)==0
            assert function(dummy,1,-1,17)==0

        script=(
            "import ctypes,sys;"
            "f=ctypes.CDLL(sys.argv[1]).stencil;"
            "f.argtypes=[ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.c_int64,ctypes.c_int64];"
            "f.restype=ctypes.c_int64;"
            "a=(ctypes.c_int64*256)(*range(256));"
            "f(a,int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]));"
            "print('INVALID_SUCCESS')"
        )
        for length,width,height in (
            (0,3,3),(1,3,3),(32,8,16),
            (256,3,-(1<<63)),(256,64,8),
        ):
            outputs=[]
            for lib in libs:
                r=subprocess.run([
                    sys.executable,"-c",script,str(lib),
                    str(length),str(width),str(height),
                ],capture_output=True,text=True,timeout=20)
                assert r.returncode!=0,(length,width,height,r.stdout)
                assert "INVALID_SUCCESS" not in r.stdout
                assert (
                    "overflow" in (r.stdout+r.stderr).lower()
                    or "bounds" in (r.stdout+r.stderr).lower()
                )
                outputs.append((r.returncode,r.stdout,r.stderr))
            assert outputs[0]==outputs[1],(length,width,height,outputs)


def test_missing_guard_never_proves_dynamic_offsets():
    src="""export fn no_guard(xs: &[i64], w: i64, base: i64) -> i64:
    mut twice: i64 = w + w
    mut high: i64 = twice + 2
    mut upper: i64 = base + high
    mut middle: i64 = base + w
    return xs[base] + xs[upper] + xs[middle]
fn main() -> i64:
    return 0
"""
    fn=next(f for f in compile_program(src).functions if f.name=="no_guard")
    same,stats=prove_dynamic_intervals_v17(fn)
    assert same is fn
    assert stats.proven_interior_loads==0
    assert stats.rejected_blocks_without_dominating_guard>=1


def test_modified_width_parameter_invalidates_guard_proof():
    fn=next(f for f in compile_program(guarded_source()).functions
            if f.name=="neighbors")
    body=next(b for b in fn.blocks if b.label.startswith("switch_negative"))
    # Deliberately malformed IR test probe: writing the guarded
    # function parameter must prevent every unsafe optimization.
    malicious=replace(
        body,instructions=(
            replace(body.instructions[2],
                    opcode=AssemblyOpcode.TCONST,
                    registers=(2,),immediate=3),
            *body.instructions[3:],
        ),
    )
    rewritten=replace(
        fn,blocks=tuple(
            malicious if b.label==body.label else b for b in fn.blocks
        ),
    )
    same,stats=prove_dynamic_intervals_v17(rewritten)
    assert same is rewritten
    assert stats.proven_interior_loads==0


def test_exhaustive_8bit_analogue_of_dynamic_width_interval_theorem():
    # All original i64 arithmetic retains overflow checks. In a
    # smaller signed range, exhaustively show that valid checked
    # extremes imply every intermediate offset is in bounds.
    lo8,hi8=-128,127
    for width in range(3,65):
        offsets=(0,1,2,width,width+2,
                 2*width,2*width+1,2*width+2)
        for base in range(lo8,hi8+1):
            left=base
            right=base+2*width+2
            if not (lo8<=left<=hi8 and lo8<=right<=hi8):
                continue
            for length in (0,1,2,8,31,64,127):
                if 0<=left<length and 0<=right<length:
                    assert all(
                        lo8<=base+offset<=hi8
                        and 0<=base+offset<length
                        for offset in offsets[1:-1]
                    )


def test_guard_cannot_reuse_bounds_across_mutating_slice_store():
    src="""export fn store_barrier(xs: &mut [i64], w: i64, base: i64) -> i64:
    match (w >= 3):
        -1:
            mut twice: i64 = w + w
            mut end: i64 = twice + 2
            mut high: i64 = base + end
            mut mid: i64 = base + w
            mut low_value: i64 = xs[base]
            mut high_value: i64 = xs[high]
            xs[base] = low_value
            return high_value + xs[mid]
        else:
            return 0
fn main() -> i64:
    return 0
"""
    fn=next(f for f in compile_program(src).functions if f.name=="store_barrier")
    assert any(
        ins.opcode is AssemblyOpcode.TSSTORE
        for block in fn.blocks for ins in block.instructions
    )
    updated,stats=prove_dynamic_intervals_v17(fn)
    assert stats.proven_interior_loads==0
    assert stats.memory_barriers>=1
    assert updated is fn
