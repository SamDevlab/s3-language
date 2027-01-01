"""Tiled MatMul V2 WGSL kernel using workgroup shared memory (`var<workgroup>`)."""

from __future__ import annotations

import hashlib

from labs.gpu.wgsl_lowering import CompiledGpuKernel, GpuBindingSpec, GpuUniformField


def build_tiled_matmul_kernel(tile_size: int = 16) -> CompiledGpuKernel:
    """Build a 2D shared-memory tiled MatMul CompiledGpuKernel for GpuRuntime."""
    if tile_size not in (8, 16):
        raise ValueError(f"unsupported tile_size={tile_size}; expected 8 or 16")
    wgsl = f"""@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
struct S3Params {{
    m: i32,
    n: i32,
    k_dim: i32,
}};
@group(0) @binding(3) var<uniform> params: S3Params;

const TILE: u32 = {tile_size}u;
var<workgroup> tileA: array<f32, {tile_size * tile_size}>;
var<workgroup> tileB: array<f32, {tile_size * tile_size}>;

@compute @workgroup_size({tile_size}, {tile_size}, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let row: u32 = gid.y;
    let col: u32 = gid.x;
    let m: u32 = u32(params.m);
    let n: u32 = u32(params.n);
    let k_dim: u32 = u32(params.k_dim);

    var acc: f32 = 0.0;
    let num_tiles: u32 = (k_dim + TILE - 1u) / TILE;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {{
        let tiled_col: u32 = t * TILE + lid.x;
        let tiled_row: u32 = t * TILE + lid.y;
        let local_idx: u32 = lid.y * TILE + lid.x;

        if (row < m && tiled_col < k_dim) {{
            tileA[local_idx] = a[row * k_dim + tiled_col];
        }} else {{
            tileA[local_idx] = 0.0;
        }}

        if (tiled_row < k_dim && col < n) {{
            tileB[local_idx] = b[tiled_row * n + col];
        }} else {{
            tileB[local_idx] = 0.0;
        }}

        workgroupBarrier();
        for (var k: u32 = 0u; k < TILE; k = k + 1u) {{
            acc = acc + tileA[lid.y * TILE + k] * tileB[k * TILE + lid.x];
        }}
        workgroupBarrier();
    }}

    if (row < m && col < n) {{
        c[row * n + col] = acc;
    }}
}}
"""
    digest = hashlib.sha256(wgsl.encode("utf-8")).hexdigest()
    return CompiledGpuKernel(
        function_name="matmul_tiled_v2",
        wgsl_source=wgsl,
        s3_source_hash=digest,
        gpu_kernel_hash=digest,
        bindings=(
            GpuBindingSpec(binding=0, name="a", kind="storage_ro", wgsl_type="array<f32>"),
            GpuBindingSpec(binding=1, name="b", kind="storage_ro", wgsl_type="array<f32>"),
            GpuBindingSpec(binding=2, name="c", kind="storage_rw", wgsl_type="array<f32>"),
            GpuBindingSpec(binding=3, name="params", kind="uniform", wgsl_type="S3Params"),
        ),
        uniform_fields=(
            GpuUniformField(name="m", wgsl_type="i32"),
            GpuUniformField(name="n", wgsl_type="i32"),
            GpuUniformField(name="k_dim", wgsl_type="i32"),
        ),
        workgroup_size=(tile_size, tile_size, 1),
        narrowing_contract="f32_explicit_tiled_v2",
    )


def build_matmul_v3_kernel(tile_size: int = 16) -> CompiledGpuKernel:
    """MatMul V3: bank-conflict-padded shared memory (TILE+1 stride) + 4x unrolled FMA inner loop."""
    if tile_size not in (8, 16):
        raise ValueError(f"unsupported tile_size={tile_size}; expected 8 or 16")
    pad = tile_size + 1
    wgsl = f"""@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
struct S3Params {{
    m: i32,
    n: i32,
    k_dim: i32,
}};
@group(0) @binding(3) var<uniform> params: S3Params;

const TILE: u32 = {tile_size}u;
const PAD: u32 = {pad}u;
var<workgroup> tileA: array<f32, {tile_size * pad}>;
var<workgroup> tileB: array<f32, {tile_size * pad}>;

@compute @workgroup_size({tile_size}, {tile_size}, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let row: u32 = gid.y;
    let col: u32 = gid.x;
    let m: u32 = u32(params.m);
    let n: u32 = u32(params.n);
    let k_dim: u32 = u32(params.k_dim);

    var acc: f32 = 0.0;
    let num_tiles: u32 = (k_dim + TILE - 1u) / TILE;
    let row_base: u32 = lid.y * PAD;
    let col_off: u32 = lid.x;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {{
        let tiled_col: u32 = t * TILE + lid.x;
        let tiled_row: u32 = t * TILE + lid.y;
        let local_idx: u32 = row_base + col_off;

        if (row < m && tiled_col < k_dim) {{
            tileA[local_idx] = a[row * k_dim + tiled_col];
        }} else {{
            tileA[local_idx] = 0.0;
        }}

        if (tiled_row < k_dim && col < n) {{
            tileB[local_idx] = b[tiled_row * n + col];
        }} else {{
            tileB[local_idx] = 0.0;
        }}

        workgroupBarrier();
        for (var k: u32 = 0u; k < TILE; k = k + 4u) {{
            acc = fma(tileA[row_base + k], tileB[k * PAD + col_off], acc);
            acc = fma(tileA[row_base + k + 1u], tileB[(k + 1u) * PAD + col_off], acc);
            acc = fma(tileA[row_base + k + 2u], tileB[(k + 2u) * PAD + col_off], acc);
            acc = fma(tileA[row_base + k + 3u], tileB[(k + 3u) * PAD + col_off], acc);
        }}
        workgroupBarrier();
    }}

    if (row < m && col < n) {{
        c[row * n + col] = acc;
    }}
}}
"""
    digest = hashlib.sha256(wgsl.encode("utf-8")).hexdigest()
    return CompiledGpuKernel(
        function_name="matmul_tiled_v3",
        wgsl_source=wgsl,
        s3_source_hash=digest,
        gpu_kernel_hash=digest,
        bindings=(
            GpuBindingSpec(binding=0, name="a", kind="storage_ro", wgsl_type="array<f32>"),
            GpuBindingSpec(binding=1, name="b", kind="storage_ro", wgsl_type="array<f32>"),
            GpuBindingSpec(binding=2, name="c", kind="storage_rw", wgsl_type="array<f32>"),
            GpuBindingSpec(binding=3, name="params", kind="uniform", wgsl_type="S3Params"),
        ),
        uniform_fields=(
            GpuUniformField(name="m", wgsl_type="i32"),
            GpuUniformField(name="n", wgsl_type="i32"),
            GpuUniformField(name="k_dim", wgsl_type="i32"),
        ),
        workgroup_size=(tile_size, tile_size, 1),
        narrowing_contract="f32_explicit_tiled_v3_fma",
    )
