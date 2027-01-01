"""V18: compiler-generated nontrapping guard, full loop-version fallback.

Tests exercise real native x86-64 S3 code and exact failure behavior.
No source width>=3 guard is present in the S3 program.
"""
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
from bootstrap.s3.backends.x86_64 import X8664Backend,generate_ffi_assembly
from bootstrap.s3.backends.x86_64.auto_guard_v18 import (
    version_stencil_with_auto_guard_v18,
)
from bootstrap.s3.pipeline import OptimizationLevel,compile_source


FIXTURE=Path(__file__).parent/"fixtures"/"s3_v18_auto_guard.s3"


def program():
    return compile_source(
        FIXTURE.read_text("utf-8"),
        optimization=OptimizationLevel.O1,
        predictive_exact=False,
    ).require_ordinary_artifacts()[1]


def target(assembly,name):
    return next(f for f in assembly.functions if f.name==name)


def loads(fn):
    return [
        (block.label,ins)
        for block in fn.blocks for ins in block.instructions
        if ins.opcode is AssemblyOpcode.TSLOAD
    ]


@pytest.mark.parametrize("name,original_blocks",(
    ("auto_neighbor",1),
    ("auto_stencil",11),
))
def test_compiler_synthesizes_exact_guard_and_original_fallback(name,original_blocks):
    original=target(program(),name)
    changed,stats=version_stencil_with_auto_guard_v18(original)
    assert stats.generated_guard
    assert stats.guarded_width_register==2
    expected_fast=1 if name=="auto_neighbor" else 7
    assert stats.cloned_fast_blocks==expected_fast
    assert stats.retained_slow_blocks==original_blocks
    assert len(changed.blocks)==1+original_blocks+expected_fast
    guards=[
        b for b in changed.blocks
        if b.label.startswith("__v18_autoguard_")
        and not b.label.endswith("__v18_autoguard_fast")
    ]
    assert len(guards)==1
    guard=guards[0]
    assert [x.opcode for x in guard.instructions]==[
        AssemblyOpcode.TCONST,AssemblyOpcode.TREL,AssemblyOpcode.TBR3
    ]
    assert guard.instructions[0].immediate==3
    assert guard.instructions[1].immediate==5
    assert guard.instructions[1].registers[1]==2
    assert guard.instructions[2].labels[0].endswith("__v18_autoguard_fast")
    assert guard.instructions[2].labels[1]==guard.instructions[2].labels[2]
    assert stats.eliminated_fast_bounds==6
    assert stats.fallback_bounds_eliminated==0
    assert len(stats.witness_records)==6
    # The original CFG is identical except that the loop's existing
    # single preheader TJMP now targets the nontrapping guard.
    old_by_label={b.label:b for b in original.blocks}
    new_by_label={b.label:b for b in changed.blocks}
    for label,before in old_by_label.items():
        after=new_by_label[label]
        old=list(before.instructions)
        now=list(after.instructions)
        if (
            old[-1].opcode is AssemblyOpcode.TJMP
            and now[-1].opcode is AssemblyOpcode.TJMP
            and now[-1].labels==(guard.label,)
        ):
            old.pop()
            now.pop()
        assert len(old)==len(now)
        assert all(x==y and x.bounds_proven==y.bounds_proven
                   for x,y in zip(old,now))
    assert sum(ins.bounds_proven for _,ins in loads(changed))==6
    assert all(
        not ins.bounds_proven for block,ins in loads(changed)
        if not block.endswith("__v18_autoguard_fast")
    )


def test_witness_records_contain_guard_and_checked_early_sites():
    fn=target(program(),"auto_stencil")
    changed,stats=version_stencil_with_auto_guard_v18(fn)
    blocks={b.label:b for b in changed.blocks}
    for record in stats.witness_records:
        block=blocks[record["block"]]
        lo=record["lower_site"]
        hi=record["upper_site"]
        mid=record["eliminated_site"]
        assert lo<mid and hi<mid
        assert record["lower_dynamic"]==[0,0]
        assert record["upper_dynamic"]==[2,2]
        assert record["guarded_true_edge"][0].startswith("__v18_autoguard_")
        assert block.instructions[lo].opcode is AssemblyOpcode.TSLOAD
        assert block.instructions[hi].opcode is AssemblyOpcode.TSLOAD
        assert not block.instructions[lo].bounds_proven
        assert not block.instructions[hi].bounds_proven
        assert block.instructions[mid].bounds_proven


def test_auto_guard_idempotent_and_default_off():
    with pytest.raises(TypeError,match="must be a bool"):
        X8664Backend(experimental_auto_guard_v18="true")
    assembly=program()
    base=generate_ffi_assembly(assembly)
    enabled=generate_ffi_assembly(
        assembly,experimental_auto_guard_v18=True,
    )
    assert enabled!=base
    assert base==generate_ffi_assembly(assembly)
    fn=target(assembly,"auto_stencil")
    result,stats=version_stencil_with_auto_guard_v18(fn)
    assert stats.generated_guard
    repeated,repeat_stats=version_stencil_with_auto_guard_v18(result)
    assert repeated is result
    assert repeat_stats.generated_guard is False
    assert repeat_stats.refusal_reason=="ALREADY_VERSIONED"


def test_ambiguous_width_or_unknown_side_effect_fails_closed():
    original=target(program(),"auto_neighbor")
    # Equivalent aliases in two parameters can both be mistaken as width
    # by an imprecise analysis. V18 requires one unique V17 proof.
    extra=replace(original,
        parameters=original.parameters+(
            replace(original.parameters[2],register=100),
        ),
    )
    out,stat=version_stencil_with_auto_guard_v18(extra)
    assert out is not extra
    assert stat.generated_guard
    assert stat.guarded_width_register==2  # unused decoy is not selected
    # Any opaque call, reference mutation or unknown side effect
    # must reject fast/slow cloning conservatively.
    original_stencil=target(program(),"auto_stencil")
    b=original_stencil.blocks[0]
    hostile=replace(
        b,instructions=(
            replace(
                b.instructions[0],
                opcode=AssemblyOpcode.TCALL,
                callee="opaque",
                result_width=0,
                registers=(),
            ),
            *b.instructions[1:],
        ),
    )
    modified=replace(
        original_stencil,
        blocks=(hostile,*original_stencil.blocks[1:]),
    )
    unchanged,why=version_stencil_with_auto_guard_v18(modified)
    assert unchanged is modified
    assert why.refusal_reason=="UNSUPPORTED_SIDE_EFFECT"


def test_nonqualifying_program_not_versioned():
    original=target(program(),"auto_neighbor")
    mutated=[]
    for b in original.blocks:
        insns=tuple(
            replace(ins,opcode=AssemblyOpcode.TMOV,registers=(ins.registers[0],ins.registers[3]))
            if ins.opcode is AssemblyOpcode.TSLOAD else ins
            for ins in b.instructions
        )
        mutated.append(replace(b,instructions=insns))
    synthetic=replace(original,blocks=tuple(mutated))
    kept,stats=version_stencil_with_auto_guard_v18(synthetic)
    assert kept is synthetic
    assert stats.generated_guard is False


def oracle_stencil(values:list[int],width:int,height:int)->int:
    total=0
    for y in range(1,height-1):
        for x in range(1,width-1):
            base=(y-1)*width+(x-1)
            offs=(0,1,2,width,width+2,2*width,2*width+1,2*width+2)
            total+=sum(values[base+off] for off in offs)
    return total


def _compile_variants(root:Path,assembly):
    outputs=[]
    for enabled in (False,True):
        native=X8664Backend(
            register_allocation=True,
            enable_hp03=False,
            max_instructions=100_000_000,
            experimental_auto_guard_v18=enabled,
        )._generate_ffi(assembly)
        s=root/f"v18_{enabled}.s"
        lib=root/f"v18_{enabled}.so"
        s.write_text(native,encoding="utf-8")
        subprocess.run(
            ["gcc","-shared","-fPIC",str(s),"-o",str(lib)],
            check=True,capture_output=True,text=True,timeout=90,
        )
        outputs.append(lib)
    return outputs


@pytest.mark.skipif(platform.system()!="Linux",reason="Linux native ELF required")
def test_native_fast_and_slow_paths_are_exact_for_multiple_widths():
    assembly=program()
    with tempfile.TemporaryDirectory(prefix="s3_v18_native_") as td:
        libraries=_compile_variants(Path(td),assembly)
        rng=random.Random(20261118)
        values=[rng.randrange(0,7) for _ in range(2048)]
        arr=(ctypes.c_int64*2048)(*values)
        for path in libraries:
            dll=ctypes.CDLL(str(path))
            neighbor=dll.auto_neighbor
            neighbor.argtypes=[
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,
            ]
            neighbor.restype=ctypes.c_int64
            for width in (-2,-1,0,1,2,3,4,5,8,16,31,64,128):
                offsets=(0,1,2,width,width+2,2*width,2*width+1,2*width+2)
                for base in (300,700,1300):
                    assert neighbor(arr,2048,width,base)==sum(
                        values[base+off] for off in offsets
                    )
            stencil=dll.auto_stencil
            stencil.argtypes=[
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,
            ]
            stencil.restype=ctypes.c_int64
            for width,height in (
                (-2,6),(-1,6),(0,6),(1,6),(2,6),
                (3,3),(3,16),(5,4),(8,16),(16,32),
                (31,32),(64,16),
            ):
                if width>=3:
                    grid=values[:width*height]
                    buffer=(ctypes.c_int64*len(grid))(*grid)
                    assert stencil(buffer,len(grid),width,height)==oracle_stencil(
                        grid,width,height
                    )
                else:
                    assert stencil(arr,2048,width,height)==0


@pytest.mark.skipif(platform.system()!="Linux",reason="Linux native ELF required")
def test_exact_native_invalid_input_diagnostics_and_overflow_order():
    assembly=program()
    with tempfile.TemporaryDirectory(prefix="s3_v18_traps_") as td:
        libraries=_compile_variants(Path(td),assembly)
        # The original slow fallback is chosen at widths <3.
        # The fast version runs only on widths >=3, and all checked
        # arithmetic and the two endpoint loads remain.
        script=(
            "import ctypes,sys;"
            "lib=ctypes.CDLL(sys.argv[1]);"
            "kind=sys.argv[2];"
            "f=getattr(lib,kind);"
            "f.argtypes=[ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.c_int64,ctypes.c_int64];"
            "f.restype=ctypes.c_int64;"
            "arr=(ctypes.c_int64*512)(*range(512));"
            "f(arr,int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]));"
            "print('UNEXPECTED_SUCCESS')"
        )
        invalid=[
            ("auto_neighbor",512,5,-1),
            ("auto_neighbor",512,8,511),
            ("auto_neighbor",0,3,0),
            ("auto_neighbor",512,2,-1),
            ("auto_neighbor",512,-1,-100),
            ("auto_neighbor",512,(1<<62),0),
            ("auto_neighbor",512,(1<<63)-1,0),
            ("auto_neighbor",512,3,(1<<63)-1),
            ("auto_neighbor",512,3,-(1<<63)),
            ("auto_stencil",0,3,3),
            ("auto_stencil",1,3,4),
            ("auto_stencil",40,8,16),
            ("auto_stencil",512,(1<<62),3),
        ]
        for name,length,width,other in invalid:
            results=[]
            for lib in libraries:
                process=subprocess.run([
                    sys.executable,"-c",script,str(lib),name,
                    str(length),str(width),str(other),
                ],capture_output=True,text=True,timeout=20)
                assert process.returncode!=0,(name,length,width,other,process.stdout)
                assert "UNEXPECTED_SUCCESS" not in process.stdout
                assert (
                    "overflow" in (process.stdout+process.stderr).lower()
                    or "bounds" in (process.stdout+process.stderr).lower()
                )
                results.append((
                    process.returncode,process.stdout,process.stderr,
                ))
            assert results[0]==results[1],(name,length,width,other,results)


@pytest.mark.skipif(platform.system()!="Linux",reason="Linux ELF required")
@pytest.mark.parametrize("budget_mode",(
    "per-instruction","exact-segment","loop-hybrid",
))
def test_native_logical_instruction_budget_exactly_matches_original(budget_mode):
    assembly=program()
    script=(
        "import ctypes,sys;"
        "lib=ctypes.CDLL(sys.argv[1]);"
        "name=sys.argv[2];"
        "fn=getattr(lib,name);"
        "fn.argtypes=[ctypes.POINTER(ctypes.c_int64),ctypes.c_int64,ctypes.c_int64,ctypes.c_int64];"
        "fn.restype=ctypes.c_int64;"
        "arr=(ctypes.c_int64*256)(*range(256));"
        "print('RESULT',fn(arr,256,int(sys.argv[3]),int(sys.argv[4])))"
    )
    # Include both values below and above the actual logical budget,
    # and an input that takes the original unoptimized width<3 route.
    cases=(
        ("auto_neighbor",5,20),
        ("auto_neighbor",2,20),
        ("auto_stencil",5,4),
    )
    budgets=(8,16,30,40,45,55,90,120,200,500,2000)
    with tempfile.TemporaryDirectory(prefix="s3_v18_budget_") as temp:
        root=Path(temp)
        for limit in budgets:
            libraries=[]
            for enabled in (False,True):
                asm=X8664Backend(
                    register_allocation=True,enable_hp03=False,
                    # Pin the HP passes this parity test was written against:
                    # since 3a040d5 they are off by default, which made the
                    # baseline skip the HP pipeline that the v18 run still uses.
                    enable_hp02=True,enable_hp10=True,
                    max_instructions=limit,
                    instruction_budget_mode=budget_mode,
                    experimental_auto_guard_v18=enabled,
                )._generate_ffi(assembly)
                src=root/f"{budget_mode}_{limit}_{enabled}.s"
                lib=root/f"{budget_mode}_{limit}_{enabled}.so"
                src.write_text(asm,encoding="utf-8")
                subprocess.run([
                    "gcc","-shared","-fPIC",str(src),"-o",str(lib),
                ],check=True,capture_output=True,timeout=90)
                libraries.append(lib)
            for name,width,value in cases:
                outputs=[]
                for lib in libraries:
                    proc=subprocess.run([
                        sys.executable,"-c",script,str(lib),name,
                        str(width),str(value),
                    ],capture_output=True,text=True,timeout=20)
                    outputs.append(
                        (proc.returncode,proc.stdout,proc.stderr)
                    )
                assert outputs[0]==outputs[1],(
                    budget_mode,limit,name,width,value,outputs
                )


def test_loop_versioning_rejects_multiple_or_noncanonical_preheaders():
    fn=target(program(),"auto_stencil")
    entry=fn.blocks[0]
    assert entry.instructions[-1].opcode is AssemblyOpcode.TJMP
    target_header=entry.instructions[-1].labels[0]
    invalid=replace(entry,instructions=(
        *entry.instructions[:-1],
        replace(
            entry.instructions[-1],
            opcode=AssemblyOpcode.TBR3,
            registers=(17,),
            labels=(target_header,target_header,target_header),
        ),
    ))
    mutated=replace(fn,blocks=(invalid,*fn.blocks[1:]))
    original,stats=version_stencil_with_auto_guard_v18(mutated)
    assert original is mutated
    assert not stats.generated_guard
    assert stats.refusal_reason=="NO_UNIQUE_CERTIFIED_DYNAMIC_STENCIL"


def test_no_new_guard_for_eligible_preexisting_source_guard():
    src="""export fn guarded(xs: &[i64], width: i64, base: i64) -> i64:
    match (width >= 3):
        -1:
            mut twice: i64 = width + width
            mut top: i64 = twice + 2
            mut u1: i64 = base + 1
            mut u2: i64 = base + 2
            mut u3: i64 = base + width
            mut u4: i64 = u3 + 2
            mut u5: i64 = base + twice
            mut u6: i64 = u5 + 1
            mut u7: i64 = base + top
            return xs[base] + xs[u7] + xs[u1] + xs[u2] + xs[u3] + xs[u4] + xs[u5] + xs[u6]
        else:
            return 0
fn main() -> i64:
    return 0
"""
    program_with_guard=compile_source(
        src,optimization=OptimizationLevel.O1,
        predictive_exact=False,
    ).require_ordinary_artifacts()[1]
    fn=target(program_with_guard,"guarded")
    same,stats=version_stencil_with_auto_guard_v18(fn)
    assert same is fn
    assert not stats.generated_guard
    assert stats.refusal_reason=="EXISTING_SOURCE_GUARD"
