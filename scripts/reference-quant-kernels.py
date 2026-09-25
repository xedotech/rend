"""Diagnostic only: run the pinned llama.cpp b11160 quantized matvec kernels
on real GGUF rows through the public ggml C API (ggml_mul_mat on a CPU
context), and compare with Rend's emulated integer-dot kernels.

`ggml_vec_dot_*`/`quantize_row_*` are internal, but the tensor API is
exported. A mul_mat over a raw quantized row + an f32 activation exercises
the engine's real quantize+dot path under the canonical CPU buffer (no
repack), which is the closest verifiable reference for Rend's emulation.

It is never packaged or used for Rend's inference path.
"""

import argparse
import ctypes as C
import hashlib
import json
import struct
from pathlib import Path

ENGINE_MARKER = "b144d125972c57eb30062524269b31bf981dfb81d36fad6a1494e18814a06acc"
MODEL_SHA256 = "590d2479d401db206fe12a4562294d2de6211e06338a6e34fbad64b32f1469d0"

# GGML type -> (block elements, block bytes)
BLOCK = {
    2: (32, 18),   # Q4_0
    6: (32, 22),   # Q5_0
    7: (32, 24),   # Q5_1
    8: (32, 34),   # Q8_0
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    20: (32, 18),  # IQ4_NL
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_string(stream):
    (n,) = struct.unpack("<Q", stream.read(8))
    return stream.read(n).decode("utf-8")


def read_value(stream, vtype):
    if vtype == 0:
        return struct.unpack("<B", stream.read(1))[0]
    if vtype == 1:
        return struct.unpack("<b", stream.read(1))[0]
    if vtype == 2:
        return struct.unpack("<H", stream.read(2))[0]
    if vtype == 3:
        return struct.unpack("<h", stream.read(2))[0]
    if vtype == 4:
        return struct.unpack("<I", stream.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", stream.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", stream.read(4))[0]
    if vtype == 7:
        return struct.unpack("<B", stream.read(1))[0] != 0
    if vtype == 8:
        return read_string(stream)
    if vtype == 9:
        (elem_type,) = struct.unpack("<I", stream.read(4))
        (count,) = struct.unpack("<Q", stream.read(8))
        return [read_value(stream, elem_type) for _ in range(count)]
    if vtype == 10:
        return struct.unpack("<Q", stream.read(8))[0]
    if vtype == 11:
        return struct.unpack("<q", stream.read(8))[0]
    if vtype == 12:
        return struct.unpack("<d", stream.read(8))[0]
    raise ValueError(f"unknown GGUF value type {vtype}")


def tensor_index(path: Path):
    with path.open("rb") as stream:
        magic, version, n_tensors, n_meta = struct.unpack("<4sIQQ", stream.read(24))
        if magic != b"GGUF":
            raise ValueError("not a GGUF file")
        alignment = 32
        for _ in range(n_meta):
            key = read_string(stream)
            (vtype,) = struct.unpack("<I", stream.read(4))
            value = read_value(stream, vtype)
            if key == "general.alignment":
                alignment = value
        tensors = {}
        for _ in range(n_tensors):
            name = read_string(stream)
            (n_dims,) = struct.unpack("<I", stream.read(4))
            dims = struct.unpack(f"<{n_dims}Q", stream.read(8 * n_dims))
            (ttype,) = struct.unpack("<I", stream.read(4))
            (offset,) = struct.unpack("<Q", stream.read(8))
            tensors[name] = (ttype, dims, offset)
        position = stream.tell()
        data_offset = (position + alignment - 1) & ~(alignment - 1)
        return tensors, data_offset


class InitParams(C.Structure):
    _fields_ = [
        ("mem_size", C.c_size_t),
        ("mem_buffer", C.c_void_p),
        ("no_alloc", C.c_bool),
    ]


def mul_mat_one_row(dlls, row_bytes: bytes, ttype: int, ncols: int, act: list) -> float:
    """Compute dot(row, act) with the engine's canonical CPU kernel."""
    base, ggml, cpu = dlls
    base.ggml_init.argtypes = [InitParams]
    base.ggml_init.restype = C.c_void_p
    base.ggml_new_tensor_2d.argtypes = [C.c_void_p, C.c_int, C.c_int64, C.c_int64]
    base.ggml_new_tensor_2d.restype = C.c_void_p
    base.ggml_mul_mat.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
    base.ggml_mul_mat.restype = C.c_void_p
    base.ggml_new_graph.argtypes = [C.c_void_p]
    base.ggml_new_graph.restype = C.c_void_p
    base.ggml_build_forward_expand.argtypes = [C.c_void_p, C.c_void_p]
    base.ggml_get_data.argtypes = [C.c_void_p]
    base.ggml_get_data.restype = C.c_void_p
    base.ggml_get_data_f32.argtypes = [C.c_void_p]
    base.ggml_get_data_f32.restype = C.POINTER(C.c_float)
    base.ggml_backend_cpu_buffer_type.restype = C.c_void_p
    base.ggml_backend_alloc_ctx_tensors.argtypes = [C.c_void_p, C.c_void_p]
    base.ggml_backend_alloc_ctx_tensors.restype = C.c_bool
    base.ggml_backend_graph_compute.argtypes = [C.c_void_p, C.c_void_p]
    base.ggml_backend_graph_compute.restype = C.c_int
    base.ggml_free.argtypes = [C.c_void_p]
    base.ggml_backend_free.argtypes = [C.c_void_p]
    cpu.ggml_backend_cpu_init.restype = C.c_void_p

    ctx = base.ggml_init(InitParams(1 << 22, None, True))
    if not ctx:
        raise RuntimeError("ggml_init failed")
    backend = cpu.ggml_backend_cpu_init()
    if not backend:
        raise RuntimeError("ggml_backend_cpu_init failed")
    try:
        weight = base.ggml_new_tensor_2d(ctx, ttype, ncols, 1)
        src = base.ggml_new_tensor_2d(ctx, 0, ncols, 1)  # GGML_TYPE_F32
        dst = base.ggml_mul_mat(ctx, weight, src)
        graph = base.ggml_new_graph(ctx)
        base.ggml_build_forward_expand(graph, dst)
        buft = base.ggml_backend_cpu_buffer_type()
        if not base.ggml_backend_alloc_ctx_tensors(ctx, backend):
            raise RuntimeError("tensor allocation failed")
        C.memmove(base.ggml_get_data(weight), row_bytes, len(row_bytes))
        C.memmove(
            base.ggml_get_data(src),
            (C.c_float * ncols)(*act),
            ncols * 4,
        )
        if base.ggml_backend_graph_compute(backend, graph) != 0:
            raise RuntimeError("ggml_backend_graph_compute failed")
        return float(base.ggml_get_data_f32(dst)[0])
    finally:
        base.ggml_free(ctx)
        base.ggml_backend_free(backend)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tensor", action="append", required=True, help="tensor name")
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--activation", default="ones", choices=["ones", "ramp"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    engine = args.engine_dir.resolve(strict=True)
    model_path = args.model.resolve(strict=True)
    if (engine / "verified.sha256").read_text().strip().lower() != ENGINE_MARKER:
        raise RuntimeError("pinned engine marker mismatch")
    if sha256(model_path) != MODEL_SHA256:
        raise RuntimeError("pinned GGUF SHA-256 mismatch")

    import os
    os.add_dll_directory(str(engine))
    dlls = []
    for name in ("ggml-base.dll", "ggml.dll", "ggml-cpu-x64.dll"):
        candidate = engine / name
        if candidate.exists():
            dlls.append(C.CDLL(str(candidate)))
    if len(dlls) != 3:
        raise RuntimeError("expected ggml-base.dll, ggml.dll and ggml-cpu-x64.dll")

    tensors, data_offset = tensor_index(model_path)
    results = {}
    with model_path.open("rb") as stream:
        for tensor_name in args.tensor:
            if tensor_name not in tensors:
                raise ValueError(f"{tensor_name} not in GGUF index")
            ttype, dims, offset = tensors[tensor_name]
            if ttype not in BLOCK:
                raise ValueError(f"{tensor_name}: unsupported type {ttype}")
            elems_per_block, block_bytes = BLOCK[ttype]
            ncols = dims[0]
            if ncols % elems_per_block:
                raise ValueError(f"{tensor_name}: width {ncols} not a block multiple")
            row_bytes = ncols // elems_per_block * block_bytes
            stream.seek(data_offset + offset + args.row * row_bytes)
            row = stream.read(row_bytes)
            if len(row) != row_bytes:
                raise ValueError("short row read")
            if args.activation == "ones":
                act = [1.0] * ncols
            else:
                act = [((i % 97) - 48) / 16.0 for i in range(ncols)]
            out = mul_mat_one_row(dlls, row, ttype, ncols, act)
            results[tensor_name] = {
                "ggml_type": ttype,
                "row": args.row,
                "columns": ncols,
                "activation": args.activation,
                "reference_dot": out,
            }
    print(json.dumps(results, indent=2))
    if args.output:
        args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
