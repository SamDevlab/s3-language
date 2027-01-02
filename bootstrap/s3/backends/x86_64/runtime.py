"""GNU assembly runtime emitted into standalone and FFI S3 artifacts."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from functools import lru_cache
import re

_RUNTIME_SYMBOL_RE = re.compile(r"\b__s3_[A-Za-z0-9_]+\b")
_RUNTIME_LABEL_DEF_RE = re.compile(r"^(__s3_[A-Za-z0-9_]+):")


def extract_runtime_symbol_references(lines: Iterable[str]) -> frozenset[str]:
    """Return every ``__s3_*`` symbol token referenced in emitted assembly lines."""

    found: set[str] = set()
    for line in lines:
        if "__s3_" in line:
            found.update(_RUNTIME_SYMBOL_RE.findall(line))
    return frozenset(found)


ERROR_MESSAGES = {
    "overflow": "runtime error: overflow\n",
    "bounds": "runtime error: bounds\n",
    "uninitialized_register": "runtime error: uninitialized register\n",
    "uninitialized_memory": "runtime error: uninitialized memory\n",
    "immutable_memory": "runtime error: immutable memory\n",
    "invalid_trit": "runtime error: invalid trit\n",
    "frame_limit": "runtime error: frame limit\n",
    "instruction_limit": "runtime error: instruction limit\n",
    "invalid_runtime_state": "runtime error: invalid runtime state\n",
    "capacity": "runtime error: dynamic buffer capacity\n",
    "allocation": "runtime error: dynamic buffer allocation\n",
    "encoding": "runtime error: invalid UTF-8\n",
    "boundary": "runtime error: invalid UTF-8 boundary\n",
}


def _error_runtime(
    *,
    recoverable_error_handler: str | None = None,
    reachable_symbols: frozenset[str] | None = None,
) -> list[str]:
    lines: list[str] = []
    for category, message in ERROR_MESSAGES.items():
        if (
            reachable_symbols is not None
            and f"__s3_fail_{category}" not in reachable_symbols
        ):
            continue
        lines.extend(
            (
                f"__s3_fail_{category}:",
                f"    lea rsi, [rip + .L__s3_error_{category}]",
                f"    mov edx, {len(message.encode('ascii'))}",
                "    jmp __s3_fail_message",
            )
        )
    need_fail_message = (
        reachable_symbols is None
        or "__s3_fail" in reachable_symbols
        or "__s3_fail_message" in reachable_symbols
    )
    need_fail_value = (
        reachable_symbols is None or "__s3_fail_value" in reachable_symbols
    )
    if recoverable_error_handler is not None:
        if need_fail_message:
            lines.extend(
                (
                    "__s3_fail:",
                    "__s3_fail_message:",
                    f"    jmp {recoverable_error_handler}",
                )
            )
        if need_fail_value:
            if lines:
                lines.append("")
            lines.extend(
                (
                    "__s3_fail_value:",
                    f"    jmp {recoverable_error_handler}",
                )
            )
        return lines

    if need_fail_message:
        lines.extend(
            (
                "__s3_fail:",
                "__s3_fail_message:",
                "    mov eax, 1",
                "    mov edi, 2",
                "    syscall",
                "    mov eax, 60",
                "    mov edi, 1",
                "    syscall",
                "    ud2",
            )
        )
    if need_fail_value:
        if lines:
            lines.append("")
        lines.extend(
            (
                "__s3_fail_value:",
                "    mov r12, rdi",
                "    mov r13, rcx",
                "    mov r14, r8",
                "    mov eax, 1",
                "    mov edi, 2",
                "    syscall",
                "    sub rsp, 64",
                "    lea rsi, [rsp + 64]",
                "    xor r15d, r15d",
                "    mov rax, r12",
                "    test rax, rax",
                "    jne .L__s3_fail_value_nonzero",
                "    dec rsi",
                "    mov byte ptr [rsi], 48",
                "    inc r15",
                "    jmp .L__s3_fail_value_write",
                ".L__s3_fail_value_nonzero:",
                "    xor r9d, r9d",
                "    test rax, rax",
                "    jns .L__s3_fail_value_digits",
                "    mov r9d, 1",
                "    neg rax",
                ".L__s3_fail_value_digits:",
                "    xor edx, edx",
                "    mov r10, 10",
                "    div r10",
                "    add dl, 48",
                "    dec rsi",
                "    mov byte ptr [rsi], dl",
                "    inc r15",
                "    test rax, rax",
                "    jne .L__s3_fail_value_digits",
                "    test r9d, r9d",
                "    je .L__s3_fail_value_write",
                "    dec rsi",
                "    mov byte ptr [rsi], 45",
                "    inc r15",
                ".L__s3_fail_value_write:",
                "    mov eax, 1",
                "    mov edi, 2",
                "    mov rdx, r15",
                "    syscall",
                "    mov eax, 1",
                "    mov edi, 2",
                "    mov rsi, r13",
                "    mov rdx, r14",
                "    syscall",
                "    mov eax, 60",
                "    mov edi, 1",
                "    syscall",
                "    ud2",
            )
        )
    return lines


def _error_data(
    *,
    reachable_symbols: frozenset[str] | None = None,
) -> list[str]:
    lines: list[str] = []
    for category, message in ERROR_MESSAGES.items():
        if (
            reachable_symbols is not None
            and f"__s3_fail_{category}" not in reachable_symbols
        ):
            continue
        escaped = message.replace("\\", "\\\\").replace("\n", "\\n")
        lines.extend(
            (
                f".L__s3_error_{category}:",
                f'    .ascii "{escaped}"',
            )
        )
    return lines


def _dynamic_runtime() -> list[str]:
    """Return the private descriptor ABI and owned buffer builtins."""

    return r"""
.type __s3_dyn_copy,@function
__s3_dyn_copy:
    test rcx,rcx
    jz .L__s3_dyn_copy_done
.L__s3_dyn_copy_loop:
    mov al,byte ptr [rsi]
    mov byte ptr [rdi],al
    inc rsi
    inc rdi
    dec rcx
    jnz .L__s3_dyn_copy_loop
.L__s3_dyn_copy_done:
    ret

.type __s3_dyn_new,@function
__s3_dyn_new:
    push r12
    mov r12,rdi
    test rdi,rdi
    js __s3_fail_capacity
    cmp rdi,67108864
    ja __s3_fail_allocation
    add rdi,24
    jc __s3_fail_capacity
    mov rsi,rdi
    xor edi,edi
    mov eax,9
    mov edx,3
    mov r10d,34
    mov r8,-1
    xor r9d,r9d
    syscall
    test rax,rax
    js __s3_fail_allocation
    lea rdx,[rax+24]
    mov qword ptr [rax],rdx
    mov qword ptr [rax+8],0
    mov qword ptr [rax+16],r12
    pop r12
    ret

.type __s3_builtin_bytes_new,@function
__s3_builtin_bytes_new:
    jmp __s3_dyn_new
.type __s3_builtin_text_new,@function
__s3_builtin_text_new:
    jmp __s3_dyn_new

.type __s3_builtin_sqrt,@function
__s3_builtin_sqrt:
    movq xmm0,rdi
    sqrtsd xmm0,xmm0
    movq rax,xmm0
    ret

.type __s3_builtin_bytes_len,@function
__s3_builtin_bytes_len:
    mov rax,[rdi]
    mov rax,[rax+8]
    ret
.type __s3_builtin_text_len,@function
__s3_builtin_text_len:
    jmp __s3_builtin_bytes_len
.type __s3_builtin_bytes_capacity,@function
__s3_builtin_bytes_capacity:
    mov rax,[rdi]
    mov rax,[rax+16]
    ret
.type __s3_builtin_text_capacity,@function
__s3_builtin_text_capacity:
    jmp __s3_builtin_bytes_capacity

.type __s3_builtin_bytes_get,@function
__s3_builtin_bytes_get:
    mov r10,[rdi]
    cmp rsi,0
    jl __s3_fail_bounds
    cmp rsi,[r10+8]
    jae __s3_fail_bounds
    mov r11,[r10]
    movzx eax,byte ptr [r11+rsi]
    ret
.type __s3_builtin_bytes_set,@function
__s3_builtin_bytes_set:
    cmp rdx,0
    jl __s3_fail_capacity
    cmp rdx,255
    jg __s3_fail_capacity
    mov r10,[rdi]
    cmp rsi,0
    jl __s3_fail_bounds
    cmp rsi,[r10+8]
    jae __s3_fail_bounds
    mov r11,[r10]
    mov byte ptr [r11+rsi],dl
    xor eax,eax
    ret
.type __s3_builtin_bytes_push,@function
__s3_builtin_bytes_push:
    cmp rsi,0
    jl __s3_fail_capacity
    cmp rsi,255
    jg __s3_fail_capacity
    mov r10,[rdi]
    mov rax,[r10+8]
    cmp rax,[r10+16]
    jae __s3_fail_capacity
    mov r11,[r10]
    mov byte ptr [r11+rax],sil
    inc rax
    mov [r10+8],rax
    xor eax,eax
    ret

.type __s3_dyn_reserve,@function
__s3_dyn_reserve:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,[rdi]
    mov r15,[r13+8]
    cmp rsi,r15
    jb __s3_fail_capacity
    cmp rsi,[r13+16]
    jbe .L__s3_dyn_reserve_done
    mov rdi,rsi
    call __s3_dyn_new
    mov r14,rax
    mov rcx,r15
    mov rsi,[r13]
    mov rdi,[r14]
    call __s3_dyn_copy
    mov [r14+8],r15
    mov [r12],r14
    mov rdi,r13
    mov rsi,[r13+16]
    add rsi,24
    mov eax,11
    syscall
.L__s3_dyn_reserve_done:
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    ret
.type __s3_builtin_bytes_reserve,@function
__s3_builtin_bytes_reserve:
    jmp __s3_dyn_reserve
.type __s3_builtin_text_reserve,@function
__s3_builtin_text_reserve:
    jmp __s3_dyn_reserve

.type __s3_dyn_clone_exact_length,@function
__s3_dyn_clone_exact_length:
    push r12
    push r13
    mov r12,[rdi]
    mov rdi,[r12+8]
    call __s3_dyn_new
    mov r13,rax
    mov rcx,[r12+8]
    mov rsi,[r12]
    mov rdi,[r13]
    call __s3_dyn_copy
    mov rax,[r12+8]
    mov [r13+8],rax
    mov rax,r13
    pop r13
    pop r12
    ret
.type __s3_dyn_clone_preserve_capacity,@function
__s3_dyn_clone_preserve_capacity:
    push r12
    push r13
    mov r12,[rdi]
    mov rdi,[r12+16]
    call __s3_dyn_new
    mov r13,rax
    mov rcx,[r12+8]
    mov rsi,[r12]
    mov rdi,[r13]
    call __s3_dyn_copy
    mov rax,[r12+8]
    mov [r13+8],rax
    mov rax,r13
    pop r13
    pop r12
    ret
.type __s3_builtin_bytes_clone,@function
__s3_builtin_bytes_clone:
    jmp __s3_dyn_clone_exact_length
.type __s3_builtin_text_clone,@function
__s3_builtin_text_clone:
    jmp __s3_dyn_clone_exact_length
.type __s3_builtin_bytes_from_text,@function
__s3_builtin_bytes_from_text:
    jmp __s3_dyn_clone_exact_length

.type __s3_dyn_concat,@function
__s3_dyn_concat:
    push r12
    push r13
    push r14
    push r15
    mov r12,[rdi]
    mov r13,[rsi]
    mov r15,[r12+8]
    mov rdi,r15
    add rdi,[r13+8]
    jc __s3_fail_capacity
    call __s3_dyn_new
    mov r14,rax
    mov rcx,r15
    mov rsi,[r12]
    mov rdi,[r14]
    call __s3_dyn_copy
    mov rcx,[r13+8]
    mov rsi,[r13]
    mov rdi,[r14]
    add rdi,r15
    call __s3_dyn_copy
    mov rax,r15
    add rax,[r13+8]
    mov [r14+8],rax
    mov rax,r14
    pop r15
    pop r14
    pop r13
    pop r12
    ret
.type __s3_builtin_bytes_concat,@function
__s3_builtin_bytes_concat:
    jmp __s3_dyn_concat
.type __s3_builtin_text_concat,@function
__s3_builtin_text_concat:
    jmp __s3_dyn_concat

.type __s3_dyn_slice,@function
__s3_dyn_slice:
    push r12
    push r13
    push r14
    push r15
    mov r12,[rdi]
    mov r14,rsi
    mov r15,rdx
    cmp r14,0
    jl __s3_fail_bounds
    cmp r15,r14
    jl __s3_fail_bounds
    cmp r15,[r12+8]
    jg __s3_fail_bounds
    mov rdi,r15
    sub rdi,r14
    call __s3_dyn_new
    mov r13,rax
    mov rcx,r15
    sub rcx,r14
    mov rsi,[r12]
    add rsi,r14
    mov rdi,[r13]
    call __s3_dyn_copy
    mov rax,r15
    sub rax,r14
    mov [r13+8],rax
    mov rax,r13
    pop r15
    pop r14
    pop r13
    pop r12
    ret
.type __s3_builtin_bytes_slice,@function
__s3_builtin_bytes_slice:
    jmp __s3_dyn_slice
.type __s3_dyn_is_boundary,@function
__s3_dyn_is_boundary:
    cmp rsi,0
    je .L__s3_boundary_yes
    cmp rsi,[rdi+8]
    je .L__s3_boundary_yes
    mov rdx,[rdi]
    movzx eax,byte ptr [rdx+rsi]
    and eax,192
    cmp eax,128
    sete al
    movzx eax,al
    xor eax,1
    ret
.L__s3_boundary_yes:
    mov eax,1
    ret
.type __s3_builtin_text_slice,@function
__s3_builtin_text_slice:
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r10,[rdi]
    cmp r13,0
    jl __s3_fail_bounds
    cmp r14,r13
    jl __s3_fail_bounds
    cmp r14,[r10+8]
    jg __s3_fail_bounds
    mov rdi,r10
    mov rsi,r13
    call __s3_dyn_is_boundary
    test eax,eax
    jz __s3_fail_boundary
    mov rdi,r10
    mov rsi,r14
    call __s3_dyn_is_boundary
    test eax,eax
    jz __s3_fail_boundary
    mov rdi,r12
    mov rsi,r13
    mov rdx,r14
    pop r14
    pop r13
    pop r12
    jmp __s3_dyn_slice

.type __s3_builtin_text_from_static,@function
__s3_builtin_text_from_static:
    push r12
    push r13
    push r14
    mov r12,rdi
    xor r13d,r13d
.L__s3_dyn_strlen:
    cmp byte ptr [r12+r13],0
    je .L__s3_dyn_strlen_done
    inc r13
    jmp .L__s3_dyn_strlen
.L__s3_dyn_strlen_done:
    mov rdi,r13
    call __s3_dyn_new
    mov r14,rax
    mov rdx,[r14]
    mov rcx,r13
    mov rsi,r12
    mov rdi,rdx
    call __s3_dyn_copy
    mov [r14+8],r13
    mov rax,r14
    pop r14
    pop r13
    pop r12
    ret

.type __s3_builtin_text_append,@function
__s3_builtin_text_append:
    push r12
    push r13
    push r14
    push r15
    mov r12,[rdi]
    mov r13,[rsi]
    mov r14,[r12+8]
    mov r15,[r13+8]
    mov rax,r14
    add rax,r15
    jc __s3_fail_capacity
    cmp rax,[r12+16]
    ja __s3_fail_capacity
    mov rcx,r15
    mov rsi,[r13]
    mov rdi,[r12]
    add rdi,r14
    call __s3_dyn_copy
    add r14,r15
    mov [r12+8],r14
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    ret
.type __s3_builtin_text_append_static,@function
__s3_builtin_text_append_static:
    push r12
    push r13
    push r14
    push r15
    mov r12,[rdi]
    mov r13,rsi
    mov r14,[r12+8]
    xor rsi,rsi
.L__s3_dyn_append_strlen:
    cmp byte ptr [r13+rsi],0
    je .L__s3_dyn_append_strlen_done
    inc rsi
    jmp .L__s3_dyn_append_strlen
.L__s3_dyn_append_strlen_done:
    mov rax,r14
    add rax,rsi
    jc __s3_fail_capacity
    cmp rax,[r12+16]
    ja __s3_fail_capacity
    mov r15,rax
    mov rcx,rsi
    mov rsi,r13
    mov rdi,[r12]
    add rdi,r14
    call __s3_dyn_copy
    mov [r12+8],r15
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    ret

.type __s3_dyn_utf8_valid,@function
__s3_dyn_utf8_valid:
    mov r10,rdi
    lea r11,[rdi+rsi]
.L__s3_utf8_loop:
    cmp r10,r11
    jae .L__s3_utf8_yes
    movzx eax,byte ptr [r10]
    mov r9d,eax
    cmp eax,128
    jb .L__s3_utf8_one
    cmp eax,194
    jb .L__s3_utf8_no
    cmp eax,223
    jbe .L__s3_utf8_two
    cmp eax,239
    jbe .L__s3_utf8_three
    cmp eax,244
    jbe .L__s3_utf8_four
    jmp .L__s3_utf8_no
.L__s3_utf8_one:
    inc r10
    jmp .L__s3_utf8_loop
.L__s3_utf8_two:
    add r10,2
    cmp r10,r11
    ja .L__s3_utf8_no
    movzx eax,byte ptr [r10-1]
    and eax,192
    cmp eax,128
    jne .L__s3_utf8_no
    jmp .L__s3_utf8_loop
.L__s3_utf8_three:
    add r10,3
    cmp r10,r11
    ja .L__s3_utf8_no
    movzx eax,byte ptr [r10-2]
    mov r8d,eax
    and eax,192
    cmp eax,128
    jne .L__s3_utf8_no
    movzx eax,byte ptr [r10-1]
    and eax,192
    cmp eax,128
    jne .L__s3_utf8_no
    cmp r9d,224
    jne .L__s3_utf8_three_not_e0
    cmp r8d,160
    jb .L__s3_utf8_no
.L__s3_utf8_three_not_e0:
    cmp r9d,237
    jne .L__s3_utf8_three_done
    cmp r8d,159
    ja .L__s3_utf8_no
.L__s3_utf8_three_done:
    jmp .L__s3_utf8_loop
.L__s3_utf8_four:
    add r10,4
    cmp r10,r11
    ja .L__s3_utf8_no
    movzx eax,byte ptr [r10-3]
    mov r8d,eax
    and eax,192
    cmp eax,128
    jne .L__s3_utf8_no
    movzx eax,byte ptr [r10-2]
    and eax,192
    cmp eax,128
    jne .L__s3_utf8_no
    movzx eax,byte ptr [r10-1]
    and eax,192
    cmp eax,128
    jne .L__s3_utf8_no
    cmp r9d,240
    jne .L__s3_utf8_four_not_f0
    cmp r8d,144
    jb .L__s3_utf8_no
.L__s3_utf8_four_not_f0:
    cmp r9d,244
    jne .L__s3_utf8_four_done
    cmp r8d,143
    ja .L__s3_utf8_no
.L__s3_utf8_four_done:
    jmp .L__s3_utf8_loop
.L__s3_utf8_yes:
    mov eax,1
    ret
.L__s3_utf8_no:
    xor eax,eax
    ret
.type __s3_builtin_text_from_bytes,@function
__s3_builtin_text_from_bytes:
    push r12
    push r14
    mov r12,[rdi]
    mov rdi,[r12]
    mov rsi,[r12+8]
    call __s3_dyn_utf8_valid
    test eax,eax
    jz __s3_fail_encoding
    mov rdi,[r12+8]
    call __s3_dyn_new
    mov r14,rax
    mov rcx,[r12+8]
    mov rsi,[r12]
    mov rdx,rcx
    mov rdi,[r14]
    call __s3_dyn_copy
    mov [r14+8],rdx
    mov rax,r14
    pop r14
    pop r12
    ret

.type __s3_builtin_text_find,@function
__s3_builtin_text_find:
    push r12
    push r13
    push r14
    push r15
    mov r12,[rdi]
    mov r13,[r12+8]
    mov r14,[rsi]
    mov r15,[r14+8]
    test r15,r15
    jz .L__s3_find_zero
    cmp r15,r13
    ja .L__s3_find_no
    xor r8d,r8d
.L__s3_find_outer:
    mov rax,r13
    sub rax,r15
    cmp r8,rax
    ja .L__s3_find_no
    mov rdi,[r12]
    add rdi,r8
    mov rsi,[r14]
    mov rcx,r15
    repe cmpsb
    je .L__s3_find_yes
    inc r8
    jmp .L__s3_find_outer
.L__s3_find_zero:
    xor eax,eax
    jmp .L__s3_find_done
.L__s3_find_yes:
    mov rax,r8
    jmp .L__s3_find_done
.L__s3_find_no:
    mov rax,-1
.L__s3_find_done:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

.type __s3_vec_new,@function
__s3_vec_new:
    test rdi,rdi
    js __s3_fail_capacity
    imul rdi,rsi
    jo __s3_fail_capacity
    jmp __s3_dyn_new
.type __s3_vec_reserve,@function
__s3_vec_reserve:
    test rsi,rsi
    js __s3_fail_capacity
    imul rsi,rdx
    jo __s3_fail_capacity
    jmp __s3_dyn_reserve

.type __s3_builtin_tryte_vector_new,@function
__s3_builtin_tryte_vector_new:
    mov esi,2
    jmp __s3_vec_new
.type __s3_builtin_i64_vector_new,@function
__s3_builtin_i64_vector_new:
    mov esi,8
    jmp __s3_vec_new
.type __s3_builtin_f64_vector_new,@function
__s3_builtin_f64_vector_new:
    mov esi,8
    jmp __s3_vec_new

.type __s3_vec_len_2,@function
__s3_vec_len_2:
    mov r10,[rdi]
    mov rax,[r10+8]
    sar rax,1
    ret
.type __s3_vec_len_8,@function
__s3_vec_len_8:
    mov r10,[rdi]
    mov rax,[r10+8]
    sar rax,3
    ret
.type __s3_vec_cap_2,@function
__s3_vec_cap_2:
    mov r10,[rdi]
    mov rax,[r10+16]
    sar rax,1
    ret
.type __s3_vec_cap_8,@function
__s3_vec_cap_8:
    mov r10,[rdi]
    mov rax,[r10+16]
    sar rax,3
    ret
.type __s3_builtin_tryte_vector_len,@function
__s3_builtin_tryte_vector_len:
    jmp __s3_vec_len_2
.type __s3_builtin_tryte_vector_capacity,@function
__s3_builtin_tryte_vector_capacity:
    jmp __s3_vec_cap_2
.type __s3_builtin_i64_vector_len,@function
__s3_builtin_i64_vector_len:
    jmp __s3_vec_len_8
.type __s3_builtin_i64_vector_capacity,@function
__s3_builtin_i64_vector_capacity:
    jmp __s3_vec_cap_8
.type __s3_builtin_f64_vector_len,@function
__s3_builtin_f64_vector_len:
    jmp __s3_vec_len_8
.type __s3_builtin_f64_vector_capacity,@function
__s3_builtin_f64_vector_capacity:
    jmp __s3_vec_cap_8

.type __s3_builtin_tryte_vector_reserve,@function
__s3_builtin_tryte_vector_reserve:
    mov edx,2
    jmp __s3_vec_reserve
.type __s3_builtin_i64_vector_reserve,@function
__s3_builtin_i64_vector_reserve:
    mov edx,8
    jmp __s3_vec_reserve
.type __s3_builtin_f64_vector_reserve,@function
__s3_builtin_f64_vector_reserve:
    mov edx,8
    jmp __s3_vec_reserve

.type __s3_vec_push_2,@function
__s3_vec_push_2:
    cmp rsi,-364
    jl __s3_fail_capacity
    cmp rsi,364
    jg __s3_fail_capacity
    mov r10,[rdi]
    mov rax,[r10+8]
    mov r8,rax
    add r8,2
    jc __s3_fail_capacity
    cmp r8,[r10+16]
    ja __s3_fail_capacity
    mov r11,[r10]
    mov word ptr [r11+rax],si
    mov [r10+8],r8
    xor eax,eax
    ret
.type __s3_vec_push_8,@function
__s3_vec_push_8:
    mov r10,[rdi]
    mov rax,[r10+8]
    mov r8,rax
    add r8,8
    jc __s3_fail_capacity
    cmp r8,[r10+16]
    ja __s3_fail_capacity
    mov r11,[r10]
    mov qword ptr [r11+rax],rsi
    mov [r10+8],r8
    xor eax,eax
    ret
.type __s3_builtin_tryte_vector_push,@function
__s3_builtin_tryte_vector_push:
    jmp __s3_vec_push_2
.type __s3_builtin_i64_vector_push,@function
__s3_builtin_i64_vector_push:
    jmp __s3_vec_push_8
.type __s3_builtin_f64_vector_push,@function
__s3_builtin_f64_vector_push:
    jmp __s3_vec_push_8

.type __s3_vec_get_2,@function
__s3_vec_get_2:
    mov r10,[rdi]
    test rsi,rsi
    js __s3_fail_bounds
    mov rax,rsi
    shl rax,1
    jc __s3_fail_bounds
    cmp rax,[r10+8]
    jae __s3_fail_bounds
    mov r11,[r10]
    movsx eax,word ptr [r11+rax]
    ret
.type __s3_vec_get_8,@function
__s3_vec_get_8:
    mov r10,[rdi]
    test rsi,rsi
    js __s3_fail_bounds
    mov rax,rsi
    shl rax,3
    jc __s3_fail_bounds
    cmp rax,[r10+8]
    jae __s3_fail_bounds
    mov r11,[r10]
    mov rax,[r11+rax]
    ret
.type __s3_builtin_tryte_vector_get,@function
__s3_builtin_tryte_vector_get:
    jmp __s3_vec_get_2
.type __s3_builtin_i64_vector_get,@function
__s3_builtin_i64_vector_get:
    jmp __s3_vec_get_8
.type __s3_builtin_f64_vector_get,@function
__s3_builtin_f64_vector_get:
    jmp __s3_vec_get_8

.type __s3_vec_set_2,@function
__s3_vec_set_2:
    cmp rdx,-364
    jl __s3_fail_capacity
    cmp rdx,364
    jg __s3_fail_capacity
    mov r10,[rdi]
    test rsi,rsi
    js __s3_fail_bounds
    mov rax,rsi
    shl rax,1
    jc __s3_fail_bounds
    cmp rax,[r10+8]
    jae __s3_fail_bounds
    mov r11,[r10]
    mov word ptr [r11+rax],dx
    xor eax,eax
    ret
.type __s3_vec_set_8,@function
__s3_vec_set_8:
    mov r10,[rdi]
    test rsi,rsi
    js __s3_fail_bounds
    mov rax,rsi
    shl rax,3
    jc __s3_fail_bounds
    cmp rax,[r10+8]
    jae __s3_fail_bounds
    mov r11,[r10]
    mov qword ptr [r11+rax],rdx
    xor eax,eax
    ret
.type __s3_builtin_tryte_vector_set,@function
__s3_builtin_tryte_vector_set:
    jmp __s3_vec_set_2
.type __s3_builtin_i64_vector_set,@function
__s3_builtin_i64_vector_set:
    jmp __s3_vec_set_8
.type __s3_builtin_f64_vector_set,@function
__s3_builtin_f64_vector_set:
    jmp __s3_vec_set_8

.type __s3_vec_pop_2,@function
__s3_vec_pop_2:
    mov r10,[rdi]
    mov rax,[r10+8]
    cmp rax,2
    jb __s3_fail_bounds
    sub rax,2
    mov [r10+8],rax
    mov r11,[r10]
    movsx eax,word ptr [r11+rax]
    ret
.type __s3_vec_pop_8,@function
__s3_vec_pop_8:
    mov r10,[rdi]
    mov rax,[r10+8]
    cmp rax,8
    jb __s3_fail_bounds
    sub rax,8
    mov [r10+8],rax
    mov r11,[r10]
    mov rax,[r11+rax]
    ret
.type __s3_builtin_tryte_vector_pop,@function
__s3_builtin_tryte_vector_pop:
    jmp __s3_vec_pop_2
.type __s3_builtin_i64_vector_pop,@function
__s3_builtin_i64_vector_pop:
    jmp __s3_vec_pop_8
.type __s3_builtin_f64_vector_pop,@function
__s3_builtin_f64_vector_pop:
    jmp __s3_vec_pop_8

.type __s3_builtin_tryte_vector_clone,@function
__s3_builtin_tryte_vector_clone:
    jmp __s3_dyn_clone_preserve_capacity
.type __s3_builtin_i64_vector_clone,@function
__s3_builtin_i64_vector_clone:
    jmp __s3_dyn_clone_preserve_capacity
.type __s3_builtin_f64_vector_clone,@function
__s3_builtin_f64_vector_clone:
    jmp __s3_dyn_clone_preserve_capacity

.type __s3_vec_slice_2,@function
__s3_vec_slice_2:
    shl rsi,1
    jo __s3_fail_bounds
    shl rdx,1
    jo __s3_fail_bounds
    jmp __s3_dyn_slice
.type __s3_vec_slice_8,@function
__s3_vec_slice_8:
    shl rsi,3
    jo __s3_fail_bounds
    shl rdx,3
    jo __s3_fail_bounds
    jmp __s3_dyn_slice
.type __s3_builtin_tryte_vector_slice,@function
__s3_builtin_tryte_vector_slice:
    jmp __s3_vec_slice_2
.type __s3_builtin_i64_vector_slice,@function
__s3_builtin_i64_vector_slice:
    jmp __s3_vec_slice_8
.type __s3_builtin_f64_vector_slice,@function
__s3_builtin_f64_vector_slice:
    jmp __s3_vec_slice_8

.type __s3_builtin_f64_vector_dot,@function
__s3_builtin_f64_vector_dot:
    mov r10,[rdi]
    mov r11,[rsi]
    mov r8,[r10+8]
    cmp r8,[r11+8]
    jne __s3_fail_bounds
    sar r8,3
    xorpd xmm0,xmm0
    test r8,r8
    jle .Ls3_dot_done
    mov rdi,[r10]
    mov rsi,[r11]
    xor rcx,rcx
    mov rax,r8
    and rax,-2
    cmp rcx,rax
    jge .Ls3_dot_tail
.Ls3_dot_vec:
    movupd xmm1,xmmword ptr [rdi+rcx*8]
    movupd xmm2,xmmword ptr [rsi+rcx*8]
    mulpd xmm1,xmm2
    addpd xmm0,xmm1
    add rcx,2
    cmp rcx,rax
    jl .Ls3_dot_vec
    movapd xmm1,xmm0
    unpckhpd xmm1,xmm1
    addsd xmm0,xmm1
.Ls3_dot_tail:
    cmp rcx,r8
    jge .Ls3_dot_done
.Ls3_dot_scalar:
    movsd xmm1,qword ptr [rdi+rcx*8]
    mulsd xmm1,qword ptr [rsi+rcx*8]
    addsd xmm0,xmm1
    inc rcx
    cmp rcx,r8
    jl .Ls3_dot_scalar
.Ls3_dot_done:
    movq rax,xmm0
    ret

.type __s3_builtin_f64_vector_axpy,@function
__s3_builtin_f64_vector_axpy:
    mov r10,[rsi]
    mov r11,[rdx]
    mov r8,[r10+8]
    cmp r8,[r11+8]
    jne __s3_fail_bounds
    sar r8,3
    test r8,r8
    jle .Ls3_axpy_done
    movq xmm0,rdi
    mov rdi,[r10]
    mov rsi,[r11]
    xor rcx,rcx
    unpcklpd xmm0,xmm0
    mov rax,r8
    and rax,-2
    cmp rcx,rax
    jge .Ls3_axpy_tail
.Ls3_axpy_vec:
    movupd xmm1,xmmword ptr [rdi+rcx*8]
    movupd xmm2,xmmword ptr [rsi+rcx*8]
    mulpd xmm1,xmm0
    addpd xmm2,xmm1
    movupd xmmword ptr [rsi+rcx*8],xmm2
    add rcx,2
    cmp rcx,rax
    jl .Ls3_axpy_vec
.Ls3_axpy_tail:
    cmp rcx,r8
    jge .Ls3_axpy_done
.Ls3_axpy_scalar:
    movsd xmm1,qword ptr [rdi+rcx*8]
    mulsd xmm1,xmm0
    addsd xmm1,qword ptr [rsi+rcx*8]
    movsd qword ptr [rsi+rcx*8],xmm1
    inc rcx
    cmp rcx,r8
    jl .Ls3_axpy_scalar
.Ls3_axpy_done:
    xor eax,eax
    ret

.type __s3_vec_len_stride,@function
__s3_vec_len_stride:
    test rsi,rsi
    jz __s3_fail_invalid_runtime_state
    mov r10,[rdi]
    mov rax,[r10+8]
    xor edx,edx
    div rsi
    ret
.type __s3_vec_capacity_stride,@function
__s3_vec_capacity_stride:
    test rsi,rsi
    jz __s3_fail_invalid_runtime_state
    mov r10,[rdi]
    mov rax,[r10+16]
    xor edx,edx
    div rsi
    ret

.type __s3_dyn_clone_descriptor,@function
__s3_dyn_clone_descriptor:
    test rdi,rdi
    jz __s3_fail_invalid_runtime_state
    push r12
    mov r12,rdi
    mov rdi,[r12+8]
    call __s3_dyn_new
    mov r10,rax
    mov rdx,[r12+8]
    mov rcx,rdx
    mov rsi,[r12]
    mov rdi,[r10]
    call __s3_dyn_copy
    mov [r10+8],rdx
    mov rax,r10
    pop r12
    ret

.type __s3_dyn_drop_descriptor,@function
__s3_dyn_drop_descriptor:
    test rdi,rdi
    jz __s3_fail_invalid_runtime_state
    mov rsi,[rdi+16]
    add rsi,24
    jc __s3_fail_capacity
    mov eax,11
    syscall
    test rax,rax
    js __s3_fail_allocation
    xor eax,eax
    ret

.type __s3_composite_vector_push,@function
__s3_composite_vector_push:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15,rcx
    mov rbx,r8
    mov r10,[r12]
    mov rax,[r10+8]
    mov r11,rax
    add r11,rbx
    jc __s3_fail_capacity
    cmp r11,[r10+16]
    ja __s3_fail_capacity
    xor ecx,ecx
.L__s3_composite_push_validate:
    cmp rcx,r15
    jae .L__s3_composite_push_store
    movzx eax,byte ptr [r14+rcx]
    mov r9,qword ptr [r13+rcx*8]
    cmp eax,0
    je .L__s3_composite_push_validate_ternary
    cmp eax,1
    je .L__s3_composite_push_validate_tryte
    cmp eax,2
    je .L__s3_composite_push_validate_next
    cmp eax,4
    ja .L__s3_composite_push_invalid
    test r9,r9
    jz .L__s3_composite_push_invalid
    jmp .L__s3_composite_push_validate_next
.L__s3_composite_push_validate_ternary:
    cmp r9,-1
    jl .L__s3_composite_push_invalid
    cmp r9,1
    jg .L__s3_composite_push_invalid
    jmp .L__s3_composite_push_validate_next
.L__s3_composite_push_validate_tryte:
    cmp r9,-364
    jl .L__s3_composite_push_invalid
    cmp r9,364
    jg .L__s3_composite_push_invalid
.L__s3_composite_push_validate_next:
    inc rcx
    jmp .L__s3_composite_push_validate
.L__s3_composite_push_invalid:
    jmp __s3_fail_invalid_runtime_state
.L__s3_composite_push_store:
    mov r10,[r12]
    mov rdi,[r10]
    xor ecx,ecx
    mov r8,[r10+8]
.L__s3_composite_push_store_loop:
    cmp rcx,r15
    jae .L__s3_composite_push_done
    movzx eax,byte ptr [r14+rcx]
    mov r9,qword ptr [r13+rcx*8]
    cmp eax,2
    jae .L__s3_composite_push_store_qword
    mov word ptr [rdi+r8],r9w
    add r8,2
    jmp .L__s3_composite_push_store_next
.L__s3_composite_push_store_qword:
    mov qword ptr [rdi+r8],r9
    add r8,8
.L__s3_composite_push_store_next:
    inc rcx
    jmp .L__s3_composite_push_store_loop
.L__s3_composite_push_done:
    mov rax,[r10+8]
    add rax,rbx
    mov [r10+8],rax
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.type __s3_composite_vector_set,@function
__s3_composite_vector_set:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rdx
    mov r14,rcx
    mov r15,r8
    mov r10,[r12]
    test rsi,rsi
    js __s3_fail_bounds
    mov rax,rsi
    imul rax,r9
    jo __s3_fail_bounds
    cmp rax,[r10+8]
    jae __s3_fail_bounds
    mov rbx,rax
    xor ecx,ecx
.L__s3_composite_set_validate:
    cmp rcx,r15
    jae .L__s3_composite_set_drop
    movzx eax,byte ptr [r14+rcx]
    mov r9,qword ptr [r13+rcx*8]
    cmp eax,0
    je .L__s3_composite_set_validate_ternary
    cmp eax,1
    je .L__s3_composite_set_validate_tryte
    cmp eax,2
    je .L__s3_composite_set_validate_next
    cmp eax,4
    ja .L__s3_composite_set_invalid
    test r9,r9
    jz .L__s3_composite_set_invalid
    jmp .L__s3_composite_set_validate_next
.L__s3_composite_set_validate_ternary:
    cmp r9,-1
    jl .L__s3_composite_set_invalid
    cmp r9,1
    jg .L__s3_composite_set_invalid
    jmp .L__s3_composite_set_validate_next
.L__s3_composite_set_validate_tryte:
    cmp r9,-364
    jl .L__s3_composite_set_invalid
    cmp r9,364
    jg .L__s3_composite_set_invalid
.L__s3_composite_set_validate_next:
    inc rcx
    jmp .L__s3_composite_set_validate
.L__s3_composite_set_invalid:
    jmp __s3_fail_invalid_runtime_state
.L__s3_composite_set_drop:
    xor ecx,ecx
    xor r8d,r8d
.L__s3_composite_set_drop_loop:
    cmp rcx,r15
    jae .L__s3_composite_set_store
    movzx eax,byte ptr [r14+rcx]
    cmp eax,3
    je .L__s3_composite_set_drop_owned
    cmp eax,4
    jne .L__s3_composite_set_drop_next
.L__s3_composite_set_drop_owned:
    mov r10,[r12]
    mov rdi,[r10]
    lea r9,[rdi+rbx]
    mov rdx,[r9+r8]
    test rdx,rdx
    jz __s3_fail_invalid_runtime_state
    push rcx
    sub rsp,8
    mov rdi,rdx
    call __s3_dyn_drop_descriptor
    add rsp,8
    pop rcx
.L__s3_composite_set_drop_next:
    movzx eax,byte ptr [r14+rcx]
    cmp eax,2
    jae .L__s3_composite_set_drop_wide
    add r8,2
    jmp .L__s3_composite_set_drop_advance
.L__s3_composite_set_drop_wide:
    add r8,8
.L__s3_composite_set_drop_advance:
    inc rcx
    jmp .L__s3_composite_set_drop_loop
.L__s3_composite_set_store:
    mov r10,[r12]
    mov rdi,[r10]
    lea r11,[rdi+rbx]
    xor ecx,ecx
    xor r8d,r8d
.L__s3_composite_set_store_loop:
    cmp rcx,r15
    jae .L__s3_composite_set_done
    movzx eax,byte ptr [r14+rcx]
    mov r9,qword ptr [r13+rcx*8]
    cmp eax,2
    jae .L__s3_composite_set_store_qword
    mov word ptr [r11+r8],r9w
    add r8,2
    jmp .L__s3_composite_set_store_next
.L__s3_composite_set_store_qword:
    mov qword ptr [r11+r8],r9
    add r8,8
.L__s3_composite_set_store_next:
    inc rcx
    jmp .L__s3_composite_set_store_loop
.L__s3_composite_set_done:
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.type __s3_composite_vector_get,@function
__s3_composite_vector_get:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rcx
    mov r15,r8
    mov rbx,r9
    mov r10,[r13]
    test rdx,rdx
    js __s3_fail_bounds
    mov rax,rdx
    imul rax,rbx
    jo __s3_fail_bounds
    cmp rax,[r10+8]
    jae __s3_fail_bounds
    mov r11,rax
    mov r10,[r10]
    lea r9,[r10+r11]
    xor ecx,ecx
    xor r8d,r8d
.L__s3_composite_get_loop:
    cmp rcx,r15
    jae .L__s3_composite_get_done
    movzx eax,byte ptr [r14+rcx]
    cmp eax,2
    jae .L__s3_composite_get_wide
    movsx rdx,word ptr [r9+r8]
    mov qword ptr [r12+rcx*8],rdx
    add r8,2
    jmp .L__s3_composite_get_next
.L__s3_composite_get_wide:
    mov rdx,qword ptr [r9+r8]
    mov qword ptr [r12+rcx*8],rdx
    add r8,8
.L__s3_composite_get_next:
    inc rcx
    jmp .L__s3_composite_get_loop
.L__s3_composite_get_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.type __s3_composite_vector_pop,@function
__s3_composite_vector_pop:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15,rcx
    mov rbx,r8
    mov r10,[r13]
    mov rax,[r10+8]
    cmp rax,rbx
    jb __s3_fail_bounds
    sub rax,rbx
    mov [r10+8],rax
    mov r11,rax
    mov r10,[r10]
    lea r9,[r10+r11]
    xor ecx,ecx
    xor r8d,r8d
.L__s3_composite_pop_loop:
    cmp rcx,r15
    jae .L__s3_composite_pop_done
    movzx eax,byte ptr [r14+rcx]
    cmp eax,2
    jae .L__s3_composite_pop_wide
    movsx rdx,word ptr [r9+r8]
    mov qword ptr [r12+rcx*8],rdx
    add r8,2
    jmp .L__s3_composite_pop_next
.L__s3_composite_pop_wide:
    mov rdx,qword ptr [r9+r8]
    mov qword ptr [r12+rcx*8],rdx
    add r8,8
.L__s3_composite_pop_next:
    inc rcx
    jmp .L__s3_composite_pop_loop
.L__s3_composite_pop_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.type __s3_composite_vector_clone,@function
__s3_composite_vector_clone:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rdi
    mov r14,rsi
    mov r15,rdx
    mov rbx,rcx
    mov r10,[r13]
    mov rdi,[r10+16]
    call __s3_dyn_new
    mov r12,rax
    mov r10,[r13]
    mov rax,[r10+8]
    mov [r12+8],rax
    mov rcx,rax
    mov rsi,[r10]
    mov rdi,[r12]
    call __s3_dyn_copy
    xor r11d,r11d
.L__s3_composite_clone_element:
    mov r10,[r13]
    cmp r11,[r10+8]
    jae .L__s3_composite_clone_done
    xor ecx,ecx
    xor edx,edx
.L__s3_composite_clone_cell:
    cmp rcx,r15
    jae .L__s3_composite_clone_next_element
    movzx eax,byte ptr [r14+rcx]
    cmp eax,3
    je .L__s3_composite_clone_owned
    cmp eax,4
    jne .L__s3_composite_clone_advance
.L__s3_composite_clone_owned:
    mov r10,[r13]
    mov rdi,[r10]
    add rdi,r11
    mov rdi,[rdi+rdx]
    test rdi,rdi
    jz __s3_fail_invalid_runtime_state
    push r11
    push rdx
    push rcx
    sub rsp,8
    call __s3_dyn_clone_descriptor
    add rsp,8
    pop rcx
    pop rdx
    pop r11
    mov r10,[r12]
    add r10,r11
    mov [r10+rdx],rax
.L__s3_composite_clone_advance:
    movzx eax,byte ptr [r14+rcx]
    cmp eax,2
    jae .L__s3_composite_clone_advance_wide
    add rdx,2
    jmp .L__s3_composite_clone_advance_next
.L__s3_composite_clone_advance_wide:
    add rdx,8
.L__s3_composite_clone_advance_next:
    inc rcx
    jmp .L__s3_composite_clone_cell
.L__s3_composite_clone_next_element:
    add r11,rbx
    jmp .L__s3_composite_clone_element
.L__s3_composite_clone_done:
    mov rax,r12
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.type __s3_composite_vector_slice,@function
__s3_composite_vector_slice:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rdi
    mov r14,rcx
    mov r15,r8
    mov rbx,r9
    test rsi,rsi
    js __s3_fail_bounds
    test rdx,rdx
    js __s3_fail_bounds
    cmp rdx,rsi
    jl __s3_fail_bounds
    mov rax,rsi
    imul rax,rbx
    jo __s3_fail_bounds
    mov r12,rax
    mov rax,rdx
    imul rax,rbx
    jo __s3_fail_bounds
    mov r11,rax
    mov r10,[r13]
    cmp r11,[r10+8]
    ja __s3_fail_bounds
    sub r11,r12
    sub rsp,16
    mov [rsp],r12
    mov [rsp+8],r11
    mov rdi,r11
    call __s3_dyn_new
    mov r12,rax
    mov r11,[rsp+8]
    mov rcx,r11
    mov r10,[r13]
    mov rsi,[r10]
    add rsi,[rsp]
    mov rdi,[r12]
    call __s3_dyn_copy
    mov [r12+8],r11
    add rsp,16
    xor r10d,r10d
.L__s3_composite_slice_element:
    mov r11,[r12+8]
    cmp r10,r11
    jae .L__s3_composite_slice_done
    xor ecx,ecx
    xor edx,edx
.L__s3_composite_slice_cell:
    cmp rcx,r15
    jae .L__s3_composite_slice_next_element
    movzx eax,byte ptr [r14+rcx]
    cmp eax,3
    je .L__s3_composite_slice_owned
    cmp eax,4
    jne .L__s3_composite_slice_advance
.L__s3_composite_slice_owned:
    mov rdi,[r12]
    add rdi,r10
    mov rdi,[rdi+rdx]
    test rdi,rdi
    jz __s3_fail_invalid_runtime_state
    push r10
    push rdx
    push rcx
    sub rsp,8
    call __s3_dyn_clone_descriptor
    add rsp,8
    pop rcx
    pop rdx
    pop r10
    mov r11,[r12]
    add r11,r10
    mov [r11+rdx],rax
.L__s3_composite_slice_advance:
    movzx eax,byte ptr [r14+rcx]
    cmp eax,2
    jae .L__s3_composite_slice_advance_wide
    add rdx,2
    jmp .L__s3_composite_slice_advance_next
.L__s3_composite_slice_advance_wide:
    add rdx,8
.L__s3_composite_slice_advance_next:
    inc rcx
    jmp .L__s3_composite_slice_cell
.L__s3_composite_slice_next_element:
    add r10,rbx
    jmp .L__s3_composite_slice_element
.L__s3_composite_slice_done:
    mov rax,r12
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.type __s3_i64_map_find,@function
__s3_i64_map_find:
    mov r10,[rdi]
    mov r11,[r10+8]
    mov r9,[r10]
    xor eax,eax
.L__s3_i64_map_find_loop:
    cmp rax,r11
    jae .L__s3_i64_map_find_no
    mov r8,[r9+rax]
    cmp r8,rsi
    je .L__s3_i64_map_find_done
    add rax,16
    jmp .L__s3_i64_map_find_loop
.L__s3_i64_map_find_no:
    mov rax,-1
.L__s3_i64_map_find_done:
    ret

.type __s3_builtin_i64_map_new,@function
__s3_builtin_i64_map_new:
    mov esi,16
    jmp __s3_vec_new
.type __s3_builtin_i64_map_len,@function
__s3_builtin_i64_map_len:
    mov r10,[rdi]
    mov rax,[r10+8]
    sar rax,4
    ret
.type __s3_builtin_i64_map_capacity,@function
__s3_builtin_i64_map_capacity:
    mov r10,[rdi]
    mov rax,[r10+16]
    sar rax,4
    ret
.type __s3_builtin_i64_map_reserve,@function
__s3_builtin_i64_map_reserve:
    mov edx,16
    jmp __s3_vec_reserve

.type __s3_builtin_i64_map_put,@function
__s3_builtin_i64_map_put:
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    call __s3_i64_map_find
    cmp rax,-1
    je .L__s3_i64_map_put_new
    mov r10,[r12]
    mov r11,[r10]
    mov [r11+rax+8],r14
    xor eax,eax
    pop r14
    pop r13
    pop r12
    ret
.L__s3_i64_map_put_new:
    mov r10,[r12]
    mov rax,[r10+8]
    mov r8,rax
    add r8,16
    jc __s3_fail_capacity
    cmp r8,[r10+16]
    ja __s3_fail_capacity
    mov r11,[r10]
    mov [r11+rax],r13
    mov [r11+rax+8],r14
    mov [r10+8],r8
    xor eax,eax
    pop r14
    pop r13
    pop r12
    ret

.type __s3_builtin_i64_map_contains,@function
__s3_builtin_i64_map_contains:
    call __s3_i64_map_find
    cmp rax,-1
    je .L__s3_i64_map_contains_no
    mov rax,-1
    ret
.L__s3_i64_map_contains_no:
    xor eax,eax
    ret
.type __s3_builtin_i64_map_get,@function
__s3_builtin_i64_map_get:
    call __s3_i64_map_find
    cmp rax,-1
    je __s3_fail_bounds
    mov r10,[rdi]
    mov r11,[r10]
    mov rax,[r11+rax+8]
    ret
.type __s3_builtin_i64_map_key_at,@function
__s3_builtin_i64_map_key_at:
    mov r10,[rdi]
    test rsi,rsi
    js __s3_fail_bounds
    mov rax,rsi
    shl rax,4
    jc __s3_fail_bounds
    cmp rax,[r10+8]
    jae __s3_fail_bounds
    mov r11,[r10]
    mov rax,[r11+rax]
    ret
.type __s3_builtin_i64_map_value_at,@function
__s3_builtin_i64_map_value_at:
    mov r10,[rdi]
    test rsi,rsi
    js __s3_fail_bounds
    mov rax,rsi
    shl rax,4
    jc __s3_fail_bounds
    cmp rax,[r10+8]
    jae __s3_fail_bounds
    mov r11,[r10]
    mov rax,[r11+rax+8]
    ret
.type __s3_builtin_i64_map_remove,@function
__s3_builtin_i64_map_remove:
    push r12
    push r13
    push r14
    mov r12,rdi
    call __s3_i64_map_find
    cmp rax,-1
    je .L__s3_i64_map_remove_done
    mov r13,rax
    mov r10,[r12]
    mov r14,[r10+8]
    mov r8,r14
    sub r8,r13
    sub r8,16
    jz .L__s3_i64_map_remove_length
    mov rdi,[r10]
    add rdi,r13
    mov rsi,rdi
    add rsi,16
    mov rcx,r8
    call __s3_dyn_copy
.L__s3_i64_map_remove_length:
    sub r14,16
    mov [r10+8],r14
.L__s3_i64_map_remove_done:
    xor eax,eax
    pop r14
    pop r13
    pop r12
    ret
.type __s3_builtin_i64_map_clone,@function
__s3_builtin_i64_map_clone:
    jmp __s3_dyn_clone_preserve_capacity

.type __s3_text_i64_map_find,@function
__s3_text_i64_map_find:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,[rsi]
    test r13,r13
    jz __s3_fail_invalid_runtime_state
    mov r10,[r12]
    mov r15,[r10+8]
    mov r9,[r10]
    xor r14d,r14d
.L__s3_text_i64_map_find_loop:
    cmp r14,r15
    jae .L__s3_text_i64_map_find_no
    mov r8,[r9+r14]
    test r8,r8
    jz __s3_fail_invalid_runtime_state
    mov r12,[r13+8]
    mov rax,[r8+8]
    cmp rax,r12
    jne .L__s3_text_i64_map_find_next
    mov rdx,[r8]
    mov rcx,[r13]
    xor eax,eax
.L__s3_text_i64_map_find_bytes:
    cmp rax,r12
    jae .L__s3_text_i64_map_find_done
    movzx r10d,byte ptr [rdx+rax]
    movzx r11d,byte ptr [rcx+rax]
    cmp r10d,r11d
    jne .L__s3_text_i64_map_find_next
    inc rax
    jmp .L__s3_text_i64_map_find_bytes
.L__s3_text_i64_map_find_next:
    add r14,16
    jmp .L__s3_text_i64_map_find_loop
.L__s3_text_i64_map_find_no:
    mov rax,-1
    jmp .L__s3_text_i64_map_find_return
.L__s3_text_i64_map_find_done:
    mov rax,r14
.L__s3_text_i64_map_find_return:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

.type __s3_builtin_text_i64_map_new,@function
__s3_builtin_text_i64_map_new:
    mov esi,16
    jmp __s3_vec_new
.type __s3_builtin_text_i64_map_len,@function
__s3_builtin_text_i64_map_len:
    mov r10,[rdi]
    mov rax,[r10+8]
    sar rax,4
    ret
.type __s3_builtin_text_i64_map_capacity,@function
__s3_builtin_text_i64_map_capacity:
    mov r10,[rdi]
    mov rax,[r10+16]
    sar rax,4
    ret
.type __s3_builtin_text_i64_map_reserve,@function
__s3_builtin_text_i64_map_reserve:
    mov edx,16
    jmp __s3_vec_reserve

.type __s3_builtin_text_i64_map_put,@function
__s3_builtin_text_i64_map_put:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    call __s3_text_i64_map_find
    cmp rax,-1
    je .L__s3_text_i64_map_put_new
    mov r10,[r12]
    mov r11,[r10]
    mov [r11+rax+8],r14
    xor eax,eax
    jmp .L__s3_text_i64_map_put_return
.L__s3_text_i64_map_put_new:
    mov r10,[r12]
    mov rax,[r10+8]
    mov r8,rax
    add rax,16
    jc __s3_fail_capacity
    cmp rax,[r10+16]
    ja __s3_fail_capacity
    push r14
    mov r15,r8
    mov r14,rax
    mov rdi,[r13]
    call __s3_dyn_clone_descriptor
    mov r8,rax
    pop r13
    mov r10,[r12]
    mov r11,[r10]
    mov [r11+r15],r8
    mov [r11+r15+8],r13
    mov [r10+8],r14
    xor eax,eax
.L__s3_text_i64_map_put_return:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

.type __s3_builtin_text_i64_map_contains,@function
__s3_builtin_text_i64_map_contains:
    call __s3_text_i64_map_find
    cmp rax,-1
    je .L__s3_text_i64_map_contains_no
    mov rax,-1
    ret
.L__s3_text_i64_map_contains_no:
    xor eax,eax
    ret
.type __s3_builtin_text_i64_map_get,@function
__s3_builtin_text_i64_map_get:
    call __s3_text_i64_map_find
    cmp rax,-1
    je __s3_fail_bounds
    mov r10,[rdi]
    mov r11,[r10]
    mov rax,[r11+rax+8]
    ret
.type __s3_builtin_text_i64_map_key_at,@function
__s3_builtin_text_i64_map_key_at:
    mov r10,[rdi]
    test rsi,rsi
    js __s3_fail_bounds
    mov rax,rsi
    shl rax,4
    jc __s3_fail_bounds
    cmp rax,[r10+8]
    jae __s3_fail_bounds
    mov r11,[r10]
    mov rdi,[r11+rax]
    jmp __s3_dyn_clone_descriptor
.type __s3_builtin_text_i64_map_value_at,@function
__s3_builtin_text_i64_map_value_at:
    mov r10,[rdi]
    test rsi,rsi
    js __s3_fail_bounds
    mov rax,rsi
    shl rax,4
    jc __s3_fail_bounds
    cmp rax,[r10+8]
    jae __s3_fail_bounds
    mov r11,[r10]
    mov rax,[r11+rax+8]
    ret
.type __s3_builtin_text_i64_map_remove,@function
__s3_builtin_text_i64_map_remove:
    push r12
    push r13
    push r14
    mov r12,rdi
    call __s3_text_i64_map_find
    cmp rax,-1
    je .L__s3_text_i64_map_remove_done
    mov r13,rax
    mov r10,[r12]
    mov rdi,[r10]
    mov rdi,[rdi+r13]
    call __s3_dyn_drop_descriptor
    mov r10,[r12]
    mov r14,[r10+8]
    mov r8,r14
    sub r8,r13
    sub r8,16
    jz .L__s3_text_i64_map_remove_length
    mov rdi,[r10]
    add rdi,r13
    mov rsi,rdi
    add rsi,16
    mov rcx,r8
    call __s3_dyn_copy
.L__s3_text_i64_map_remove_length:
    sub r14,16
    mov [r10+8],r14
.L__s3_text_i64_map_remove_done:
    xor eax,eax
    pop r14
    pop r13
    pop r12
    ret
.type __s3_builtin_text_i64_map_clone,@function
__s3_builtin_text_i64_map_clone:
    push r12
    push r13
    push r14
    push r15
    mov r15,[rdi]
    mov rdi,[r15+16]
    call __s3_dyn_new
    mov r12,rax
    mov r13,[r15+8]
    mov [r12+8],r13
    mov rcx,r13
    mov rsi,[r15]
    mov rdi,[r12]
    call __s3_dyn_copy
    xor r14d,r14d
.L__s3_text_i64_map_clone_loop:
    cmp r14,r13
    jae .L__s3_text_i64_map_clone_done
    mov r10,[r15]
    mov rdi,[r10+r14]
    call __s3_dyn_clone_descriptor
    mov r10,[r12]
    mov [r10+r14],rax
    add r14,16
    jmp .L__s3_text_i64_map_clone_loop
.L__s3_text_i64_map_clone_done:
    mov rax,r12
    pop r15
    pop r14
    pop r13
    pop r12
    ret

.type __s3_i64_set_find,@function
__s3_i64_set_find:
    mov r10,[rdi]
    mov r11,[r10+8]
    mov r9,[r10]
    xor eax,eax
.L__s3_i64_set_find_loop:
    cmp rax,r11
    jae .L__s3_i64_set_find_no
    mov r8,[r9+rax]
    cmp r8,rsi
    je .L__s3_i64_set_find_done
    add rax,8
    jmp .L__s3_i64_set_find_loop
.L__s3_i64_set_find_no:
    mov rax,-1
.L__s3_i64_set_find_done:
    ret
.type __s3_builtin_i64_set_new,@function
__s3_builtin_i64_set_new:
    jmp __s3_builtin_i64_vector_new
.type __s3_builtin_i64_set_len,@function
__s3_builtin_i64_set_len:
    jmp __s3_builtin_i64_vector_len
.type __s3_builtin_i64_set_capacity,@function
__s3_builtin_i64_set_capacity:
    jmp __s3_builtin_i64_vector_capacity
.type __s3_builtin_i64_set_reserve,@function
__s3_builtin_i64_set_reserve:
    jmp __s3_builtin_i64_vector_reserve
.type __s3_builtin_i64_set_add,@function
__s3_builtin_i64_set_add:
    push r12
    mov r12,rsi
    call __s3_i64_set_find
    cmp rax,-1
    jne .L__s3_i64_set_add_done
    mov rsi,r12
    call __s3_vec_push_8
.L__s3_i64_set_add_done:
    xor eax,eax
    pop r12
    ret
.type __s3_builtin_i64_set_contains,@function
__s3_builtin_i64_set_contains:
    call __s3_i64_set_find
    cmp rax,-1
    je .L__s3_i64_set_contains_no
    mov rax,-1
    ret
.L__s3_i64_set_contains_no:
    xor eax,eax
    ret
.type __s3_builtin_i64_set_remove,@function
__s3_builtin_i64_set_remove:
    push r12
    push r13
    push r14
    mov r12,rdi
    call __s3_i64_set_find
    cmp rax,-1
    je .L__s3_i64_set_remove_done
    mov r13,rax
    mov r10,[r12]
    mov r14,[r10+8]
    mov r8,r14
    sub r8,r13
    sub r8,8
    jz .L__s3_i64_set_remove_length
    mov rdi,[r10]
    add rdi,r13
    mov rsi,rdi
    add rsi,8
    mov rcx,r8
    call __s3_dyn_copy
.L__s3_i64_set_remove_length:
    sub r14,8
    mov [r10+8],r14
.L__s3_i64_set_remove_done:
    xor eax,eax
    pop r14
    pop r13
    pop r12
    ret
.type __s3_builtin_i64_set_at,@function
__s3_builtin_i64_set_at:
    jmp __s3_vec_get_8
.type __s3_builtin_i64_set_clone,@function
__s3_builtin_i64_set_clone:
    jmp __s3_dyn_clone_preserve_capacity
.type __s3_builtin_host_capability_grant,@function
__s3_builtin_host_capability_grant:
    cmp rdi,1
    jb __s3_fail_bounds
    cmp rdi,3
    ja __s3_fail_bounds
    mov rax,rdi
    ret
.type __s3_resource_find,@function
__s3_resource_find:
    mov rax,[rdi]
    test rax,rax
    jz .L__s3_resource_find_no
    lea r10,[rip+__s3_resource_slots]
    xor ecx,ecx
.L__s3_resource_find_loop:
    cmp qword ptr [r10+rcx*8],rax
    je .L__s3_resource_find_match
    inc ecx
    cmp ecx,3
    jb .L__s3_resource_find_loop
.L__s3_resource_find_no:
    mov rax,-1
    jmp .L__s3_resource_find_done
.L__s3_resource_find_match:
    mov rax,rcx
.L__s3_resource_find_done:
    ret
.type __s3_builtin_resource_open,@function
__s3_builtin_resource_open:
    cmp rdi,1
    jb __s3_fail_bounds
    cmp rdi,3
    ja __s3_fail_bounds
    mov r10,rdi
    lea r11,[rip+__s3_resource_slots]
    xor ecx,ecx
.L__s3_resource_open_loop:
    cmp qword ptr [r11+rcx*8],0
    je .L__s3_resource_open_slot
    inc ecx
    cmp ecx,3
    jb .L__s3_resource_open_loop
    jmp __s3_fail_capacity
.L__s3_resource_open_slot:
    lea rdx,[rip+__s3_resource_generations]
    inc qword ptr [rdx+rcx*8]
    mov rax,[rdx+rcx*8]
    mov r8,r10
    shl r8,56
    mov r9,rcx
    inc r9
    shl r9,48
    or rax,r8
    or rax,r9
    mov [r11+rcx*8],rax
    ret
.type __s3_builtin_resource_is_open,@function
__s3_builtin_resource_is_open:
    call __s3_resource_find
    cmp rax,-1
    je .L__s3_resource_is_open_no
    mov rax,-1
    ret
.L__s3_resource_is_open_no:
    xor eax,eax
    ret
.type __s3_builtin_resource_kind,@function
__s3_builtin_resource_kind:
    call __s3_resource_find
    cmp rax,-1
    je __s3_fail_bounds
    mov r10,[rdi]
    shr r10,56
    mov rax,r10
    ret
.type __s3_builtin_resource_invoke,@function
__s3_builtin_resource_invoke:
    call __s3_resource_find
    cmp rax,-1
    je __s3_fail_bounds
    xor eax,eax
    ret
.type __s3_builtin_resource_close,@function
__s3_builtin_resource_close:
    call __s3_resource_find
    cmp rax,-1
    je __s3_fail_bounds
    lea r11,[rip+__s3_resource_slots]
    mov qword ptr [r11+rax*8],0
    mov qword ptr [rdi],0
    xor eax,eax
    ret
""".strip("\n").splitlines()


@lru_cache(maxsize=1)
def _dynamic_runtime_units() -> tuple[
    tuple[frozenset[str], frozenset[str], tuple[str, ...]], ...
]:
    """Split ``_dynamic_runtime()`` into self-contained function units."""

    raw_blocks: list[list[str]] = []
    current: list[str] = []
    for line in _dynamic_runtime():
        if line.startswith(".type __s3_"):
            if current:
                raw_blocks.append(current)
            current = [line]
        elif current or line.strip():
            current.append(line)
    if current:
        raw_blocks.append(current)

    units: list[tuple[frozenset[str], frozenset[str], tuple[str, ...]]] = []
    for block in raw_blocks:
        defined: set[str] = set()
        referenced: set[str] = set()
        for line in block:
            label_match = _RUNTIME_LABEL_DEF_RE.match(line)
            if label_match is not None:
                defined.add(label_match.group(1))
                continue
            if line.startswith((".type ", ".size ")):
                continue
            if "__s3_" in line:
                referenced.update(_RUNTIME_SYMBOL_RE.findall(line))
        units.append((frozenset(defined), frozenset(referenced - defined), tuple(block)))
    return tuple(units)


def _collect_reachable_runtime_symbols(
    referenced_symbols: Collection[str],
    *,
    include_standalone_entry: bool,
) -> frozenset[str]:
    """Return the deterministic transitive closure of needed ``__s3_*`` runtime symbols."""

    reachable = set(referenced_symbols)
    if include_standalone_entry:
        reachable.add("_start")
        reachable.add("__s3_print_i64")

    units = _dynamic_runtime_units()
    changed = True
    while changed:
        changed = False
        if "__s3_tryte_min" in reachable and "__s3_tryte_max" not in reachable:
            reachable.add("__s3_tryte_max")
            changed = True
        elif "__s3_tryte_max" in reachable and "__s3_tryte_min" not in reachable:
            reachable.add("__s3_tryte_min")
            changed = True
        for defined, refs, _ in units:
            if defined & reachable:
                before = len(reachable)
                reachable.update(refs)
                if len(reachable) != before:
                    changed = True
        for category in ERROR_MESSAGES:
            if f"__s3_fail_{category}" in reachable:
                for target in ("__s3_fail", "__s3_fail_message"):
                    if target not in reachable:
                        reachable.add(target)
                        changed = True
    return frozenset(reachable)


def _render_dynamic_runtime_lines(
    reachable_symbols: frozenset[str] | None,
) -> list[str]:
    if reachable_symbols is None:
        return _dynamic_runtime()
    lines: list[str] = []
    for defined, _, block in _dynamic_runtime_units():
        if defined & reachable_symbols:
            lines.extend(block)
    return lines


def render_runtime(
    *,
    include_standalone_entry: bool = True,
    recoverable_error_handler: str | None = None,
    referenced_symbols: Collection[str] | None = None,
    main_return_f64: bool = False,
    max_instructions: int = 100_000,
    uses_remaining_budget: bool = False,
) -> str:
    """Return deterministic Intel-syntax GNU assembly for the native runtime.

    When ``referenced_symbols`` is omitted, the full runtime is emitted (used by
    direct runtime contract tests). When provided by the x86-64 emitter, only
    the transitively reachable runtime helpers, error stubs, and resource BSS
    slots are emitted.
    """

    reachable = (
        None
        if referenced_symbols is None
        else _collect_reachable_runtime_symbols(
            referenced_symbols,
            include_standalone_entry=include_standalone_entry,
        )
    )
    prefix = "program returned: "
    include_print_i64 = reachable is None or "__s3_print_i64" in reachable
    include_print_f64 = include_standalone_entry and main_return_f64
    include_tryte_extreme = (
        reachable is None
        or "__s3_tryte_min" in reachable
        or "__s3_tryte_max" in reachable
    )
    dynamic_lines = _render_dynamic_runtime_lines(reachable)
    error_lines = _error_runtime(
        recoverable_error_handler=recoverable_error_handler,
        reachable_symbols=reachable,
    )
    error_data_lines = _error_data(reachable_symbols=reachable)

    text_blocks: list[list[str]] = []
    if include_standalone_entry:
        if main_return_f64:
            text_blocks.append(
                [
                    ".globl _start",
                    ".type _start, @function",
                    "_start:",
                    "    and rsp, -16",
                    "    sub rsp, 16",
                    "    call s3_main",
                    "    movsd qword ptr [rsp], xmm0",
                    "    mov eax, 1",
                    "    mov edi, 1",
                    "    lea rsi, [rip + .L__s3_result_prefix]",
                    f"    mov edx, {len(prefix)}",
                    "    syscall",
                    "    movsd xmm0, qword ptr [rsp]",
                    "    call __s3_print_f64",
                    "    mov eax, 60",
                    "    xor edi, edi",
                    "    syscall",
                    "    ud2",
                    ".size _start, .-_start",
                ]
            )
        else:
            text_blocks.append(
                [
                    ".globl _start",
                    ".type _start, @function",
                    "_start:",
                    "    and rsp, -16",
                    "    call s3_main",
                    "    mov r12, rax",
                    "    mov eax, 1",
                    "    mov edi, 1",
                    "    lea rsi, [rip + .L__s3_result_prefix]",
                    f"    mov edx, {len(prefix)}",
                    "    syscall",
                    "    mov rdi, r12",
                    "    call __s3_print_i64",
                    "    mov eax, 60",
                    "    xor edi, edi",
                    "    syscall",
                    "    ud2",
                    ".size _start, .-_start",
                ]
            )
    else:
        if uses_remaining_budget:
            text_blocks.append(
                [
                    ".globl s3_reset_fuel",
                    ".type s3_reset_fuel, @function",
                    "s3_reset_fuel:",
                    f"    movabs rax, {max_instructions}",
                    "    mov qword ptr [rip + __s3_instruction_remaining], rax",
                    "    mov qword ptr [rip + __s3_instruction_count], 0",
                    "    mov qword ptr [rip + __s3_frame_count], 0",
                    "    ret",
                    ".size s3_reset_fuel, .-s3_reset_fuel",
                    "",
                    ".globl s3_set_fuel",
                    ".type s3_set_fuel, @function",
                    "s3_set_fuel:",
                    "    xor eax, eax",
                    "    test rdi, rdi",
                    "    cmovns rax, rdi",
                    "    mov qword ptr [rip + __s3_instruction_remaining], rax",
                    "    mov qword ptr [rip + __s3_instruction_count], 0",
                    "    mov qword ptr [rip + __s3_frame_count], 0",
                    "    ret",
                    ".size s3_set_fuel, .-s3_set_fuel",
                    "",
                    ".globl s3_remaining_fuel",
                    ".type s3_remaining_fuel, @function",
                    "s3_remaining_fuel:",
                    "    mov rax, qword ptr [rip + __s3_instruction_remaining]",
                    "    ret",
                    ".size s3_remaining_fuel, .-s3_remaining_fuel",
                ]
            )
        else:
            text_blocks.append(
                [
                    ".globl s3_reset_fuel",
                    ".type s3_reset_fuel, @function",
                    "s3_reset_fuel:",
                    "    mov qword ptr [rip + __s3_instruction_count], 0",
                    "    mov qword ptr [rip + __s3_frame_count], 0",
                    "    ret",
                    ".size s3_reset_fuel, .-s3_reset_fuel",
                    "",
                    ".globl s3_set_fuel",
                    ".type s3_set_fuel, @function",
                    "s3_set_fuel:",
                    f"    movabs rax, {max_instructions}",
                    "    sub rax, rdi",
                    "    mov qword ptr [rip + __s3_instruction_count], rax",
                    "    mov qword ptr [rip + __s3_frame_count], 0",
                    "    ret",
                    ".size s3_set_fuel, .-s3_set_fuel",
                    "",
                    ".globl s3_remaining_fuel",
                    ".type s3_remaining_fuel, @function",
                    "s3_remaining_fuel:",
                    f"    movabs rax, {max_instructions}",
                    "    sub rax, qword ptr [rip + __s3_instruction_count]",
                    "    ret",
                    ".size s3_remaining_fuel, .-s3_remaining_fuel",
                ]
            )
    if include_print_f64:
        text_blocks.append(
            [
                ".type __s3_print_f64, @function",
                "__s3_print_f64:",
                "    push rbp",
                "    mov rbp, rsp",
                "    sub rsp, 128",
                "    movq rax, xmm0",
                "    mov r9, rax",
                "    shr r9, 63",
                "    movabs r10, 0x7FFFFFFFFFFFFFFF",
                "    and rax, r10",
                "    movabs r11, 0x7FF0000000000000",
                "    cmp rax, r11",
                "    ja .L__s3_pf64_nan",
                "    je .L__s3_pf64_inf",
                "    test rax, rax",
                "    je .L__s3_pf64_zero",
                "    movq xmm0, rax",
                "    lea rdi, [rbp - 112]",
                "    mov rcx, rdi",
                "    test r9, r9",
                "    je .L__s3_pf64_nosign",
                "    mov byte ptr [rcx], 45",
                "    inc rcx",
                ".L__s3_pf64_nosign:",
                "    movabs rax, 0x43ABC16D674EC800",
                "    movq xmm1, rax",
                "    ucomisd xmm0, xmm1",
                "    jae .L__s3_pf64_sci",
                "    cvttsd2si r8, xmm0",
                "    cvtsi2sd xmm1, r8",
                "    subsd xmm0, xmm1",
                "    movabs rax, 0x426D1A94A2000000",
                "    movq xmm2, rax",
                "    mulsd xmm0, xmm2",
                "    cvtsd2si r10, xmm0",
                "    movabs r11, 1000000000000",
                "    cmp r10, r11",
                "    jl .L__s3_pf64_nocarry",
                "    sub r10, r11",
                "    inc r8",
                ".L__s3_pf64_nocarry:",
                "    lea rsi, [rbp - 16]",
                "    xor edx, edx",
                "    mov rax, r8",
                "    test rax, rax",
                "    jne .L__s3_pf64_intloop",
                "    dec rsi",
                "    mov byte ptr [rsi], 48",
                "    inc rdx",
                "    jmp .L__s3_pf64_intcopy",
                ".L__s3_pf64_intloop:",
                "    push rdx",
                "    xor edx, edx",
                "    mov r11, 10",
                "    div r11",
                "    add dl, 48",
                "    dec rsi",
                "    mov byte ptr [rsi], dl",
                "    pop rdx",
                "    inc rdx",
                "    test rax, rax",
                "    jne .L__s3_pf64_intloop",
                ".L__s3_pf64_intcopy:",
                "    mov al, byte ptr [rsi]",
                "    mov byte ptr [rcx], al",
                "    inc rsi",
                "    inc rcx",
                "    dec rdx",
                "    jne .L__s3_pf64_intcopy",
                "    mov byte ptr [rcx], 46",
                "    inc rcx",
                "    lea rsi, [rbp - 16]",
                "    mov rax, r10",
                "    mov r8, 12",
                ".L__s3_pf64_fracloop:",
                "    xor edx, edx",
                "    mov r11, 10",
                "    div r11",
                "    add dl, 48",
                "    dec rsi",
                "    mov byte ptr [rsi], dl",
                "    dec r8",
                "    jne .L__s3_pf64_fracloop",
                "    mov r8, 12",
                ".L__s3_pf64_strip:",
                "    cmp r8, 1",
                "    jle .L__s3_pf64_fraccopy",
                "    cmp byte ptr [rsi + r8 - 1], 48",
                "    jne .L__s3_pf64_fraccopy",
                "    dec r8",
                "    jmp .L__s3_pf64_strip",
                ".L__s3_pf64_fraccopy:",
                "    mov al, byte ptr [rsi]",
                "    mov byte ptr [rcx], al",
                "    inc rsi",
                "    inc rcx",
                "    dec r8",
                "    jne .L__s3_pf64_fraccopy",
                "    mov byte ptr [rcx], 10",
                "    inc rcx",
                "    mov rsi, rdi",
                "    mov rdx, rcx",
                "    sub rdx, rdi",
                "    mov eax, 1",
                "    mov edi, 1",
                "    syscall",
                "    leave",
                "    ret",
                ".L__s3_pf64_sci:",
                "    xor r12d, r12d",
                "    movabs rax, 0x4024000000000000",
                "    movq xmm1, rax",
                ".L__s3_pf64_sciloop:",
                "    ucomisd xmm0, xmm1",
                "    jb .L__s3_pf64_scidone",
                "    divsd xmm0, xmm1",
                "    inc r12",
                "    jmp .L__s3_pf64_sciloop",
                ".L__s3_pf64_scidone:",
                "    cvttsd2si r8, xmm0",
                "    add r8b, 48",
                "    mov byte ptr [rcx], r8b",
                "    inc rcx",
                "    mov byte ptr [rcx], 46",
                "    inc rcx",
                "    sub r8b, 48",
                "    movzx r8, r8b",
                "    cvtsi2sd xmm2, r8",
                "    subsd xmm0, xmm2",
                "    movabs rax, 0x426D1A94A2000000",
                "    movq xmm2, rax",
                "    mulsd xmm0, xmm2",
                "    cvtsd2si r10, xmm0",
                "    lea rsi, [rbp - 16]",
                "    mov rax, r10",
                "    mov r8, 12",
                ".L__s3_pf64_scifrac:",
                "    xor edx, edx",
                "    mov r11, 10",
                "    div r11",
                "    add dl, 48",
                "    dec rsi",
                "    mov byte ptr [rsi], dl",
                "    dec r8",
                "    jne .L__s3_pf64_scifrac",
                "    mov r8, 12",
                ".L__s3_pf64_scicopy:",
                "    mov al, byte ptr [rsi]",
                "    mov byte ptr [rcx], al",
                "    inc rsi",
                "    inc rcx",
                "    dec r8",
                "    jne .L__s3_pf64_scicopy",
                "    mov byte ptr [rcx], 101",
                "    inc rcx",
                "    mov byte ptr [rcx], 43",
                "    inc rcx",
                "    lea rsi, [rbp - 16]",
                "    mov rax, r12",
                "    xor r8d, r8d",
                ".L__s3_pf64_exploop:",
                "    xor edx, edx",
                "    mov r11, 10",
                "    div r11",
                "    add dl, 48",
                "    dec rsi",
                "    mov byte ptr [rsi], dl",
                "    inc r8",
                "    test rax, rax",
                "    jne .L__s3_pf64_exploop",
                ".L__s3_pf64_expcopy:",
                "    mov al, byte ptr [rsi]",
                "    mov byte ptr [rcx], al",
                "    inc rsi",
                "    inc rcx",
                "    dec r8",
                "    jne .L__s3_pf64_expcopy",
                "    mov byte ptr [rcx], 10",
                "    inc rcx",
                "    mov rsi, rdi",
                "    mov rdx, rcx",
                "    sub rdx, rdi",
                "    mov eax, 1",
                "    mov edi, 1",
                "    syscall",
                "    leave",
                "    ret",
                ".L__s3_pf64_zero:",
                "    lea rsi, [rbp - 16]",
                "    mov rdx, 4",
                "    test r9, r9",
                "    je .L__s3_pf64_pzero",
                "    mov byte ptr [rsi], 45",
                "    mov byte ptr [rsi + 1], 48",
                "    mov byte ptr [rsi + 2], 46",
                "    mov byte ptr [rsi + 3], 48",
                "    mov byte ptr [rsi + 4], 10",
                "    mov rdx, 5",
                "    jmp .L__s3_pf64_emit",
                ".L__s3_pf64_pzero:",
                "    mov byte ptr [rsi], 48",
                "    mov byte ptr [rsi + 1], 46",
                "    mov byte ptr [rsi + 2], 48",
                "    mov byte ptr [rsi + 3], 10",
                "    jmp .L__s3_pf64_emit",
                ".L__s3_pf64_nan:",
                "    lea rsi, [rbp - 16]",
                "    mov byte ptr [rsi], 110",
                "    mov byte ptr [rsi + 1], 97",
                "    mov byte ptr [rsi + 2], 110",
                "    mov byte ptr [rsi + 3], 10",
                "    mov rdx, 4",
                "    jmp .L__s3_pf64_emit",
                ".L__s3_pf64_inf:",
                "    lea rsi, [rbp - 16]",
                "    test r9, r9",
                "    je .L__s3_pf64_pinf",
                "    mov byte ptr [rsi], 45",
                "    mov byte ptr [rsi + 1], 105",
                "    mov byte ptr [rsi + 2], 110",
                "    mov byte ptr [rsi + 3], 102",
                "    mov byte ptr [rsi + 4], 10",
                "    mov rdx, 5",
                "    jmp .L__s3_pf64_emit",
                ".L__s3_pf64_pinf:",
                "    mov byte ptr [rsi], 105",
                "    mov byte ptr [rsi + 1], 110",
                "    mov byte ptr [rsi + 2], 102",
                "    mov byte ptr [rsi + 3], 10",
                "    mov rdx, 4",
                ".L__s3_pf64_emit:",
                "    mov eax, 1",
                "    mov edi, 1",
                "    syscall",
                "    leave",
                "    ret",
                ".size __s3_print_f64, .-__s3_print_f64",
            ]
        )
    if include_print_i64:
        text_blocks.append(
            [
                ".type __s3_print_i64, @function",
                "__s3_print_i64:",
                "    push rbp",
                "    mov rbp, rsp",
                "    sub rsp, 64",
                "    lea rsi, [rbp - 1]",
                "    mov byte ptr [rsi], 10",
                "    mov r8, 1",
                "    mov rax, rdi",
                "    test rax, rax",
                "    jne .L__s3_print_nonzero",
                "    dec rsi",
                "    mov byte ptr [rsi], 48",
                "    inc r8",
                "    jmp .L__s3_print_write",
                ".L__s3_print_nonzero:",
                "    xor r9d, r9d",
                "    test rax, rax",
                "    jns .L__s3_print_digits",
                "    mov r9d, 1",
                "    neg rax",
                ".L__s3_print_digits:",
                "    xor edx, edx",
                "    mov r10, 10",
                "    div r10",
                "    add dl, 48",
                "    dec rsi",
                "    mov byte ptr [rsi], dl",
                "    inc r8",
                "    test rax, rax",
                "    jne .L__s3_print_digits",
                "    test r9d, r9d",
                "    je .L__s3_print_write",
                "    dec rsi",
                "    mov byte ptr [rsi], 45",
                "    inc r8",
                ".L__s3_print_write:",
                "    mov eax, 1",
                "    mov edi, 1",
                "    mov rdx, r8",
                "    syscall",
                "    leave",
                "    ret",
                ".size __s3_print_i64, .-__s3_print_i64",
            ]
        )
    if include_tryte_extreme:
        text_blocks.append(
            [
                ".type __s3_tryte_min, @function",
                "__s3_tryte_min:",
                "    xor r11d, r11d",
                "    jmp .L__s3_tryte_extreme",
                ".size __s3_tryte_min, .-__s3_tryte_min",
                "",
                ".type __s3_tryte_max, @function",
                "__s3_tryte_max:",
                "    mov r11d, 1",
                ".L__s3_tryte_extreme:",
                "    push r12",
                "    push r13",
                "    push r14",
                "    push r15",
                "    mov r12, rdi",
                "    mov r13, rsi",
                "    xor r14d, r14d",
                "    mov r15, 1",
                "    mov ecx, 6",
                "    mov r10, 3",
                ".L__s3_tryte_digit_loop:",
                "    mov rax, r12",
                "    cqo",
                "    idiv r10",
                "    cmp rdx, 2",
                "    jne .L__s3_tryte_left_negative_two",
                "    mov rdx, -1",
                "    inc rax",
                "    jmp .L__s3_tryte_left_ready",
                ".L__s3_tryte_left_negative_two:",
                "    cmp rdx, -2",
                "    jne .L__s3_tryte_left_ready",
                "    mov rdx, 1",
                "    dec rax",
                ".L__s3_tryte_left_ready:",
                "    mov r12, rax",
                "    mov r8, rdx",
                "    mov rax, r13",
                "    cqo",
                "    idiv r10",
                "    cmp rdx, 2",
                "    jne .L__s3_tryte_right_negative_two",
                "    mov rdx, -1",
                "    inc rax",
                "    jmp .L__s3_tryte_right_ready",
                ".L__s3_tryte_right_negative_two:",
                "    cmp rdx, -2",
                "    jne .L__s3_tryte_right_ready",
                "    mov rdx, 1",
                "    dec rax",
                ".L__s3_tryte_right_ready:",
                "    mov r13, rax",
                "    mov r9, rdx",
                "    test r11d, r11d",
                "    jne .L__s3_tryte_select_max",
                "    cmp r8, r9",
                "    cmovg r8, r9",
                "    jmp .L__s3_tryte_selected",
                ".L__s3_tryte_select_max:",
                "    cmp r8, r9",
                "    cmovl r8, r9",
                ".L__s3_tryte_selected:",
                "    imul r8, r15",
                "    add r14, r8",
                "    imul r15, r15, 3",
                "    dec ecx",
                "    jne .L__s3_tryte_digit_loop",
                "    mov rax, r14",
                "    pop r15",
                "    pop r14",
                "    pop r13",
                "    pop r12",
                "    ret",
                ".size __s3_tryte_max, .-__s3_tryte_max",
            ]
        )
    if dynamic_lines:
        text_blocks.append(dynamic_lines)
    if error_lines:
        text_blocks.append(error_lines)

    lines: list[str] = []
    if text_blocks:
        lines.append(".section .text")
        for index, block in enumerate(text_blocks):
            if index > 0:
                lines.append("")
            lines.extend(block)

    rodata_lines: list[str] = []
    if include_standalone_entry or reachable is None:
        rodata_lines.extend(
            (
                ".L__s3_result_prefix:",
                f'    .ascii "{prefix}"',
            )
        )
    rodata_lines.extend(error_data_lines)
    if rodata_lines:
        if lines:
            lines.append("")
        lines.append(".section .rodata")
        lines.extend(rodata_lines)

    include_resources_bss = (
        reachable is None
        or "__s3_resource_slots" in reachable
        or "__s3_resource_generations" in reachable
    )
    if lines:
        lines.append("")
    lines.extend(
        (
            ".section .bss",
            "    .align 8",
            "__s3_frame_count:",
            "    .zero 8",
            "    .align 8",
            "__s3_instruction_count:",
            "    .zero 8",
        )
    )
    if include_resources_bss:
        lines.extend(
            (
                "    .align 8",
                "__s3_resource_slots:",
                "    .zero 24",
                "    .align 8",
                "__s3_resource_generations:",
                "    .zero 24",
            )
        )
    lines.extend(
        (
            "",
            '.section .note.GNU-stack,"",@progbits',
        )
    )
    return "\n".join(lines) + "\n"
