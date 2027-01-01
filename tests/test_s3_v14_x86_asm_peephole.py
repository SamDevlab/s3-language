"""V14 opt-in, general x86 assembly peephole with exact FFI differential."""
from __future__ import annotations

import ctypes
import platform
from pathlib import Path
import random
import subprocess
import tempfile

import pytest

from bootstrap.s3.backends.x86_64.asm_peephole_v14 import (
    optimize_s3_asm_v14,
)
from bootstrap.s3.backends.x86_64 import X8664Backend,generate_ffi_assembly
from bootstrap.s3.pipeline import compile_source,OptimizationLevel


SOURCE="""export fn sum_to_n(n: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    while i < n:
        acc = acc + i
        i = i + 1
    return acc

export fn count_bits(v: i64) -> i64:
    mut count: i64 = 0
    mut remaining: i64 = v
    while remaining > 0:
        remaining = i64_and(remaining, remaining - 1)
        count = count + 1
    return count

export fn identity(v: i64) -> i64:
    return v

fn main() -> i64:
    return 0
"""


def test_peep_only_deletes_exact_64_bit_no_flags_identities():
    assembly=(".intel_syntax noprefix\n"
              "entry:\n"
              "    mov rax, rax\n"
              "    mov eax, eax\n"
              "    lea rdx, [rdx]\n"
              "    jmp .L_next\n"
              ".L_next:\n"
              "    mov r10, r11\n"
              "    jmp .L_else\n"
              "    inc rax\n"
              ".L_else:\n"
              "    jz .L_next\n"
              "    ret\n")
    optimized,stats=optimize_s3_asm_v14(assembly)
    assert stats.dropped_self_moves==1
    assert stats.dropped_identity_lea==1
    assert stats.dropped_fallthrough_jumps==1
    assert "mov eax, eax" in optimized  # eax self-move zero extends
    assert "mov r10, r11" in optimized
    assert "jmp .L_else" in optimized
    assert "jz .L_next" in optimized
    assert "mov rax, rax" not in optimized
    assert optimize_s3_asm_v14(optimized)[0]==optimized


def test_peephole_no_unsafe_cross_label_or_directive_rewrite():
    assembly=("    jmp .L\n"
              "    .p2align 4\n"
              ".L:\n"
              "    mov rax, [rax]\n"
              "    lea rax, [rax+8]\n"
              "    mov eax, eax\n"
              "    cmp rax, 0\n"
              "    jne .L\n")
    updated,counts=optimize_s3_asm_v14(assembly)
    assert updated==assembly
    assert counts.changed_instruction_count==0


def test_optin_type_contract_and_public_ffi_entry():
    with pytest.raises(TypeError, match="must be a bool"):
        X8664Backend(experimental_asm_peephole_v14="true")
    result=compile_source(SOURCE,optimization=OptimizationLevel.O1)
    _,program=result.require_ordinary_artifacts()
    base=generate_ffi_assembly(program)
    by_flag=generate_ffi_assembly(program,experimental_asm_peephole_v14=True)
    expected,_=optimize_s3_asm_v14(base)
    assert by_flag==expected
    assert generate_ffi_assembly(program)==base


@pytest.mark.skipif(platform.system()!="Linux",reason="Linux ELF FFI required")
def test_native_ffi_real_results_o1_vs_experimental_peephole():
    _,program=compile_source(
        SOURCE,optimization=OptimizationLevel.O1,
        predictive_exact=False,
    ).require_ordinary_artifacts()
    baseline=X8664Backend.scientific(max_instructions=1_000_000)._generate_ffi(program)
    enabled=X8664Backend.scientific(
        max_instructions=1_000_000,
        experimental_asm_peephole_v14=True,
    )._generate_ffi(program)
    expected,stats=optimize_s3_asm_v14(baseline)
    assert enabled==expected
    assert stats.changed_instruction_count>=1
    with tempfile.TemporaryDirectory(prefix="s3_v14_asm_ffi_") as tmp:
        libs=[]
        for idx,src in enumerate((baseline,enabled)):
            asm_path=Path(tmp)/f"v{idx}.s"
            so_path=Path(tmp)/f"v{idx}.so"
            asm_path.write_text(src,encoding="utf-8")
            subprocess.run(
                ["gcc","-shared","-fPIC",str(asm_path),"-o",str(so_path)],
                check=True,capture_output=True,text=True,timeout=45,
            )
            libs.append(ctypes.CDLL(str(so_path)))
        rng=random.Random(14002026)
        cases={
            "identity":[-(1<<63),-1,0,1,(1<<63)-1,*[rng.randrange(-(1<<62),1<<62) for _ in range(30)]],
            "sum_to_n":[0,1,2,16,100,1000],
            "count_bits":[0,1,2,3,37,1023,2**31-1,2**62-1],
        }
        for name,values in cases.items():
            for lib in libs:
                fn=getattr(lib,name)
                fn.argtypes=[ctypes.c_int64]
                fn.restype=ctypes.c_int64
                for v in values:
                    actual=fn(v)
                    if name=="identity":
                        expected_value=v
                    elif name=="sum_to_n":
                        expected_value=v*(v-1)//2
                    else:
                        expected_value=v.bit_count()
                    assert actual==expected_value,(name,v,actual,expected_value)
