"""V16 signed-i64 interval proof: exact native x86 + conservative traps."""
from __future__ import annotations

from dataclasses import replace
import ctypes
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile

import pytest

from bootstrap.s3.assembly import AssemblyOpcode
from bootstrap.s3.backends.x86_64 import X8664Backend, generate_ffi_assembly
from bootstrap.s3.backends.x86_64.slice_interval_v16 import (
    prove_slice_intervals_v16,
)
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def eight_neighbors_source(width: int = 5) -> str:
    offsets=(0,1,2,width,width+2,2*width,2*width+1,2*width+2)
    assert offsets[-1]<=64 and 3<=width<=16
    decls="\n".join(
        f"    mut index_{offset}: i64 = base + {offset}"
        for offset in offsets[1:]
    )
    expr=" + ".join(
        ["xs[base]","xs[index_"+str(offsets[-1])+"]"]
        +["xs[index_"+str(x)+"]" for x in offsets[1:-1]]
    )
    return (
        f"export fn neighbors(xs: &[i64], base: i64) -> i64:\n"
        f"{decls}\n"
        f"    return {expr}\n"
        f"fn main() -> i64:\n    return 0\n"
    )


def asm_source(src:str):
    return compile_source(src,optimization=OptimizationLevel.O1,
                          predictive_exact=False).require_ordinary_artifacts()[1]


def slice_sites(fn):
    return [
        (blk.label,i,x)
        for blk in fn.blocks for i,x in enumerate(blk.instructions)
        if x.opcode is AssemblyOpcode.TSLOAD
    ]


@pytest.mark.parametrize("width", [5,7,16])
def test_real_eight_neighbor_ir_uses_checked_endpoints(width):
    program=asm_source(eight_neighbors_source(width))
    fn=next(f for f in program.functions if f.name=="neighbors")
    output,stats=prove_slice_intervals_v16(fn)
    before=slice_sites(fn)
    after=slice_sites(output)
    assert len(before)==len(after)==8
    assert [x.bounds_proven for _,_,x in before]==[False]*8
    assert [x.bounds_proven for _,_,x in after]==[False,False]+[True]*6
    assert stats.proven_interior_loads==6
    assert stats.checked_endpoint_loads==2
    assert not stats.skipped_due_to_hp03
    assert len(stats.proof_witnesses)==6
    blocks={b.label:b for b in fn.blocks}
    for proof in stats.proof_witnesses:
        bl=blocks[proof.block]
        assert 0<=proof.lower_checked_instruction<proof.load_instruction
        assert 0<=proof.upper_checked_instruction<proof.load_instruction
        assert 0<=proof.lower_offset<proof.target_offset<proof.upper_offset<=64
        assert proof.upper_offset-proof.lower_offset<=64
        low=bl.instructions[proof.lower_checked_instruction]
        high=bl.instructions[proof.upper_checked_instruction]
        target=bl.instructions[proof.load_instruction]
        assert low.opcode is AssemblyOpcode.TSLOAD and not low.bounds_proven
        assert high.opcode is AssemblyOpcode.TSLOAD and not high.bounds_proven
        assert target.opcode is AssemblyOpcode.TSLOAD and not target.bounds_proven
        assert low.registers[1:3]==high.registers[1:3]==target.registers[1:3]
        assert low.reference_target==high.reference_target==target.reference_target
    # Repeat must never invent new witnesses from already-proven loads.
    repeated,second=prove_slice_intervals_v16(output)
    assert repeated==output
    assert second.proven_interior_loads==0


def test_strict_optin_and_baseline_output_unchanged():
    with pytest.raises(TypeError,match="must be a bool"):
        X8664Backend(experimental_slice_interval_v16="yes")
    program=asm_source(eight_neighbors_source())
    baseline=generate_ffi_assembly(program)
    enabled=generate_ffi_assembly(
        program,experimental_slice_interval_v16=True,
    )
    assert enabled!=baseline
    assert generate_ffi_assembly(program)==baseline
    assert baseline.count("jae .L__s3_failure_site_")-enabled.count(
        "jae .L__s3_failure_site_"
    )==6


def test_different_reference_and_unknown_offset_are_not_proven():
    src="""export fn no_cross(xs: &[i64], ys: &[i64], base: i64, offset: i64) -> i64:
    mut high: i64 = base + 8
    mut extra: i64 = base + offset
    return xs[base] + xs[high] + ys[extra]
fn main() -> i64:
    return 0
"""
    fn=next(f for f in asm_source(src).functions if f.name=="no_cross")
    changed,stats=prove_slice_intervals_v16(fn)
    assert stats.proven_interior_loads==0
    assert len(slice_sites(changed))==len(slice_sites(fn))


def test_after_store_removes_all_interval_witnesses():
    src="""export fn store_barrier(xs: &mut [i64], base: i64) -> i64:
    mut high: i64 = base + 8
    mut middle: i64 = base + 4
    mut a: i64 = xs[base]
    mut b: i64 = xs[high]
    xs[base] = a
    return xs[middle]
fn main() -> i64:
    return 0
"""
    fn=next(f for f in asm_source(src).functions if f.name=="store_barrier")
    changed,stats=prove_slice_intervals_v16(fn)
    assert stats.proven_interior_loads==0
    assert stats.conservative_barriers>=1


def test_no_forward_proof_and_no_outside_interval_proof():
    src="""export fn bad_order(xs: &[i64], base: i64) -> i64:
    mut mid: i64 = base + 3
    mut high: i64 = base + 8
    mut outside: i64 = base + 9
    return xs[base] + xs[mid] + xs[high] + xs[outside]
fn main() -> i64:
    return 0
"""
    fn=next(f for f in asm_source(src).functions if f.name=="bad_order")
    changed,stats=prove_slice_intervals_v16(fn)
    assert stats.proven_interior_loads==0


def test_hp03_fast_path_is_not_modified():
    fn=next(f for f in asm_source(eight_neighbors_source()).functions
            if f.name=="neighbors")
    block=fn.blocks[0]
    marked=replace(block,label="test__fast_some_header",
                   instructions=(
                       replace(block.instructions[0],bounds_proven=True),
                       *block.instructions[1:],
                   ))
    synthetic=replace(fn,blocks=(marked,))
    unchanged,stats=prove_slice_intervals_v16(synthetic)
    assert unchanged is synthetic
    assert stats.skipped_due_to_hp03
    assert stats.proven_interior_loads==0


def _signed(value:int,bits:int)->int:
    mask=(1<<bits)-1
    v=value&mask
    return v-(1<<bits) if v&(1<<(bits-1)) else v


def test_modular_i8_small_span_exhaustive_endpoints_are_sound():
    # 8-bit checked arithmetic is a bounded analogue of i64: test
    # every possible signed base and multiple wide + narrow spans,
    # with boundaries around zero, max and signed discontinuity.
    for base in range(-128,128):
        for lower,upper in ((0,2),(0,8),(0,32),(0,64),
                            (1,9),(8,40),(16,64)):
            for length in (1,2,3,8,31,64,127):
                lo=_signed(base+lower,8)
                hi=_signed(base+upper,8)
                if 0<=lo<length and 0<=hi<length:
                    assert all(
                        0<=_signed(base+offset,8)<length
                        for offset in range(lower+1,upper)
                    )


@pytest.mark.skipif(platform.system()!="Linux",reason="Linux ELF x86 required")
@pytest.mark.parametrize("width", [5,7,16])
def test_real_native_x86_stencil_parity_and_exact_trap_categories(width):
    program=asm_source(eight_neighbors_source(width))
    with tempfile.TemporaryDirectory(prefix="s3_v16_native_neighbor_") as td:
        variants=[]
        for optimize in (False,True):
            backend=X8664Backend(
                register_allocation=True,enable_hp03=False,
                max_instructions=5_000_000,
                experimental_slice_interval_v16=optimize,
            )
            assembly=backend._generate_ffi(program)
            src=Path(td)/f"neighbor_{optimize}.s"
            lib=Path(td)/f"neighbor_{optimize}.so"
            src.write_text(assembly,"utf-8")
            subprocess.run(
                ["gcc","-shared","-fPIC",str(src),"-o",str(lib)],
                check=True,capture_output=True,timeout=45,
            )
            variants.append(lib)
        rng=random.Random(16112026+width)
        values=[rng.randrange(0,15) for _ in range(256)]
        data=(ctypes.c_int64*256)(*values)
        offsets=(0,1,2,width,width+2,2*width,2*width+1,2*width+2)
        for lib in variants:
            fn=ctypes.CDLL(str(lib)).neighbors
            fn.argtypes=[ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.c_int64]
            fn.restype=ctypes.c_int64
            for base in (0,1,2,31,100,255-(2*width+2)):
                expected=sum(values[base+offset] for offset in offsets)
                assert fn(data,256,base)==expected

        # Both compiled native variants MUST fail with the same class
        # of diagnostic (bounds or signed i64 overflow), not produce
        # a success code or read out-of-range memory.
        script=(
            "import ctypes,sys;"
            "lib=ctypes.CDLL(sys.argv[1]);"
            "fn=lib.neighbors;"
            "fn.argtypes=[ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.c_int64];"
            "fn.restype=ctypes.c_int64;"
            "arr=(ctypes.c_int64*256)(*range(256));"
            "fn(arr,int(sys.argv[2]),int(sys.argv[3]));"
            "print('UNEXPECTED_SUCCESS')"
        )
        for length,base in (
            (256,-1),
            (256,256-(2*width+1)),
            (0,0),
            (256,(1<<63)-1),
            (256,(1<<63)-4),
            (256,-(1<<63)),
        ):
            signatures=[]
            outputs=[]
            for lib in variants:
                child=subprocess.run(
                    [sys.executable,"-c",script,str(lib),str(length),str(base)],
                    capture_output=True,text=True,timeout=20,
                )
                assert child.returncode!=0
                assert "UNEXPECTED_SUCCESS" not in child.stdout
                trace=(child.stdout+"\n"+child.stderr).lower()
                category=("overflow" if "overflow" in trace else
                          "bounds" if "bounds" in trace else "other")
                assert category in {"overflow","bounds"},(base,trace)
                signatures.append(category)
                outputs.append((child.returncode,child.stdout,child.stderr))
            assert signatures[0]==signatures[1],(length,base,signatures)
            assert outputs[0]==outputs[1],(length,base,outputs)


def test_span_exceeding_64_is_rejected_without_guessing():
    src="""export fn too_wide(xs: &[i64], base: i64) -> i64:
    mut high: i64 = base + 65
    mut middle: i64 = base + 32
    return xs[base] + xs[high] + xs[middle]
fn main() -> i64:
    return 0
"""
    fn=next(f for f in asm_source(src).functions if f.name=="too_wide")
    result,stats=prove_slice_intervals_v16(fn)
    assert stats.proven_interior_loads==0
    assert result is fn


def test_intervening_call_never_reuses_interval_witness():
    src="""fn opaque(v: i64) -> i64:
    return v

export fn across_call(xs: &[i64], base: i64) -> i64:
    mut high: i64 = base + 8
    mut middle: i64 = base + 4
    mut low_value: i64 = xs[base]
    mut high_value: i64 = xs[high]
    mut changed: i64 = opaque(low_value)
    return changed + high_value + xs[middle]

fn main() -> i64:
    return 0
"""
    assembly=compile_source(
        src,optimization=OptimizationLevel.O0,
        predictive_exact=False,
    ).require_ordinary_artifacts()[1]
    fn=next(f for f in assembly.functions if f.name=="across_call")
    assert any(
        x.opcode is AssemblyOpcode.TCALL
        for b in fn.blocks for x in b.instructions
    )
    _,stats=prove_slice_intervals_v16(fn)
    assert stats.proven_interior_loads==0
    assert stats.conservative_barriers>=1


def test_actual_i64_endpoint_monotonicity_at_signed_extremes():
    i64_min=-(1<<63)
    i64_max=(1<<63)-1
    bases=(
        i64_min,i64_min+1,i64_min+64,-66,-64,-1,0,1,
        64,1024,i64_max-66,i64_max-64,i64_max-1,i64_max,
    )
    lengths=(0,1,2,7,64,1024,i64_max)
    for base in bases:
        for lo,hi in ((0,2),(0,12),(0,34),(0,50),
                      (0,64),(1,63),(2,64)):
            low=base+lo
            high=base+hi
            if not (i64_min<=low<=i64_max and
                    i64_min<=high<=i64_max):
                continue
            for length in lengths:
                if 0<=low<length and 0<=high<length:
                    for middle in range(lo+1,hi):
                        index=base+middle
                        assert i64_min<=index<=i64_max
                        assert 0<=index<length
