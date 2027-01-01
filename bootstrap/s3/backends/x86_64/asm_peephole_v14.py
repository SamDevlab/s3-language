"""V14 opt-in conservatively local x86-64 assembly cleanups.

This module consumes ONLY assembly emitted by S3's own x86 backend,
not arbitrary user-supplied asm. Rewrites are limited to proven
architectural identities that do not change flags:
- `mov r64, r64` (not a 32-bit self-move, which zero extends)
- unconditional `jmp label` when the immediately next line is `label:`
- `lea r64, [r64]` for ordinary 64-bit GPRs.

No memory, stack, arithmetic, flags, control-flow semantics,
condition codes, traps or instruction-budget counters are deleted.
All alternatives remain experimental and default disabled.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

_R64="(?:rax|rbx|rcx|rdx|rsi|rdi|rbp|rsp|r8|r9|r10|r11|r12|r13|r14|r15)"
_SELF_MOV=re.compile(r"^([ \t]*)mov[ \t]+("+_R64+r"),[ \t]*\2[ \t]*(?:#.*)?$")
_SELF_LEA=re.compile(r"^([ \t]*)lea[ \t]+("+_R64+r"),[ \t]*\[\2\][ \t]*(?:#.*)?$")
_DIRECT_JMP=re.compile(r"^[ \t]*jmp[ \t]+([.$a-zA-Z_][.$a-zA-Z_0-9]*)[ \t]*(?:#.*)?$")
_DIRECT_LABEL=re.compile(r"^([.$a-zA-Z_][.$a-zA-Z_0-9]*):[ \t]*(?:#.*)?$")


@dataclass(frozen=True,slots=True)
class AsmPeepholeStatsV14:
    dropped_self_moves: int
    dropped_identity_lea: int
    dropped_fallthrough_jumps: int

    @property
    def changed_instruction_count(self) -> int:
        return self.dropped_self_moves+self.dropped_identity_lea+self.dropped_fallthrough_jumps


def optimize_s3_asm_v14(source: str) -> tuple[str,AsmPeepholeStatsV14]:
    if type(source) is not str or not source:
        raise ValueError("S3_X86_ASM_SOURCE_REQUIRED")
    lines=source.splitlines(keepends=True)
    out=[]
    mov=lea=jmp=0
    for i,line in enumerate(lines):
        current=line.rstrip("\r\n")
        # Do not delete instructions on labels or directives.
        if _SELF_MOV.fullmatch(current):
            mov+=1
            continue
        if _SELF_LEA.fullmatch(current):
            lea+=1
            continue
        match=_DIRECT_JMP.fullmatch(current)
        if match and i+1<len(lines):
            label=_DIRECT_LABEL.fullmatch(lines[i+1].rstrip("\r\n"))
            if label and label.group(1)==match.group(1):
                jmp+=1
                continue
        out.append(line)
    return "".join(out),AsmPeepholeStatsV14(mov,lea,jmp)
