"""Diagnostic only: read one pinned llama.cpp b11160 CPU logit vector via its C ABI.

The ctypes structures match include/llama.h at b11160, not a stable ABI:
https://github.com/ggml-org/llama.cpp/blob/b11160/include/llama.h
This script is never packaged or used for Rend's inference path.
"""

import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path

ENGINE_MARKER = "b144d125972c57eb30062524269b31bf981dfb81d36fad6a1494e18814a06acc"
MODEL_SHA256 = "590d2479d401db206fe12a4562294d2de6211e06338a6e34fbad64b32f1469d0"


class ModelParams(C.Structure):
    _fields_ = [
        ("devices", C.c_void_p),
        ("tensor_buft_overrides", C.c_void_p),
        ("n_gpu_layers", C.c_int32),
        ("split_mode", C.c_int32),
        ("load_mode", C.c_int32),
        ("lazy_mode", C.c_int32),
        ("main_gpu", C.c_int32),
        ("tensor_split", C.c_void_p),
        ("progress_callback", C.c_void_p),
        ("progress_callback_user_data", C.c_void_p),
        ("kv_overrides", C.c_void_p),
        ("vocab_only", C.c_bool),
        ("check_tensors", C.c_bool),
        ("use_extra_bufts", C.c_bool),
        ("no_host", C.c_bool),
        ("no_alloc", C.c_bool),
        ("load_mtp", C.c_bool),
    ]


class ContextParams(C.Structure):
    _fields_ = [
        ("n_ctx", C.c_uint32),
        ("n_batch", C.c_uint32),
        ("n_ubatch", C.c_uint32),
        ("n_seq_max", C.c_uint32),
        ("n_rs_seq", C.c_uint32),
        ("n_outputs_max", C.c_uint32),
        ("n_outputs_max_per_seq", C.c_uint32),
        ("n_threads", C.c_int32),
        ("n_threads_batch", C.c_int32),
        ("ctx_type", C.c_int32),
        ("rope_scaling_type", C.c_int32),
        ("pooling_type", C.c_int32),
        ("attention_type", C.c_int32),
        ("flash_attn_type", C.c_int32),
        ("rope_freq_base", C.c_float),
        ("rope_freq_scale", C.c_float),
        ("yarn_ext_factor", C.c_float),
        ("yarn_attn_factor", C.c_float),
        ("yarn_beta_fast", C.c_float),
        ("yarn_beta_slow", C.c_float),
        ("yarn_orig_ctx", C.c_uint32),
        ("defrag_thold", C.c_float),
        ("cb_eval", C.c_void_p),
        ("cb_eval_user_data", C.c_void_p),
        ("type_k", C.c_int32),
        ("type_v", C.c_int32),
        ("abort_callback", C.c_void_p),
        ("abort_callback_data", C.c_void_p),
        ("embeddings", C.c_bool),
        ("offload_kqv", C.c_bool),
        ("no_perf", C.c_bool),
        ("op_offload", C.c_bool),
        ("swa_full", C.c_bool),
        ("kv_unified", C.c_bool),
        ("samplers", C.c_void_p),
        ("n_samplers", C.c_size_t),
        ("ctx_other", C.c_void_p),
    ]


class Batch(C.Structure):
    _fields_ = [
        ("n_tokens", C.c_int32),
        ("token", C.POINTER(C.c_int32)),
        ("embd", C.POINTER(C.c_float)),
        ("pos", C.POINTER(C.c_int32)),
        ("n_seq_id", C.POINTER(C.c_int32)),
        ("seq_id", C.POINTER(C.POINTER(C.c_int32))),
        ("logits", C.POINTER(C.c_int8)),
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--token-id",
        type=str,
        required=True,
        help="single token ID or comma-separated token ID sequence",
    )
    parser.add_argument("--inspect-ids", type=int, nargs="+", required=True)
    parser.add_argument("--trace-layers", action="store_true")
    parser.add_argument(
        "--no-repack",
        action="store_true",
        help="disable CPU_REPACK extra buffer types to force canonical vec_dot kernels",
    )
    parser.add_argument(
        "--trace-pattern",
        default="l_out,result_norm",
        help="comma-separated node-name substrings captured by --trace-layers",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    engine = args.engine_dir.resolve(strict=True)
    model_path = args.model.resolve(strict=True)
    if (engine / "verified.sha256").read_text().strip().lower() != ENGINE_MARKER:
        raise RuntimeError("pinned engine marker mismatch")
    if sha256(model_path) != MODEL_SHA256:
        raise RuntimeError("pinned GGUF SHA-256 mismatch")
    os.add_dll_directory(str(engine))
    dll = C.CDLL(str(engine / "llama.dll"))
    ggml = C.CDLL(str(engine / "ggml.dll"))
    ggml_base = C.CDLL(str(engine / "ggml-base.dll"))
    ggml.ggml_backend_load.argtypes = [C.c_char_p]
    ggml.ggml_backend_load.restype = C.c_void_p
    ggml.ggml_backend_reg_count.argtypes = []
    ggml.ggml_backend_reg_count.restype = C.c_size_t
    ggml_base.ggml_get_name.argtypes = [C.c_void_p]
    ggml_base.ggml_get_name.restype = C.c_char_p
    ggml_base.ggml_nelements.argtypes = [C.c_void_p]
    ggml_base.ggml_nelements.restype = C.c_int64
    ggml_base.ggml_get_data_f32.argtypes = [C.c_void_p]
    ggml_base.ggml_get_data_f32.restype = C.POINTER(C.c_float)
    dll.llama_version.argtypes = []
    dll.llama_version.restype = C.c_char_p
    dll.llama_backend_init.argtypes = []
    dll.llama_backend_free.argtypes = []
    dll.llama_model_default_params.argtypes = []
    dll.llama_model_default_params.restype = ModelParams
    dll.llama_context_default_params.argtypes = []
    dll.llama_context_default_params.restype = ContextParams
    dll.llama_model_load_from_file.argtypes = [C.c_char_p, ModelParams]
    dll.llama_model_load_from_file.restype = C.c_void_p
    dll.llama_model_free.argtypes = [C.c_void_p]
    dll.llama_init_from_model.argtypes = [C.c_void_p, ContextParams]
    dll.llama_init_from_model.restype = C.c_void_p
    dll.llama_free.argtypes = [C.c_void_p]
    dll.llama_model_get_vocab.argtypes = [C.c_void_p]
    dll.llama_model_get_vocab.restype = C.c_void_p
    dll.llama_vocab_n_tokens.argtypes = [C.c_void_p]
    dll.llama_vocab_n_tokens.restype = C.c_int32
    dll.llama_batch_get_one.argtypes = [C.POINTER(C.c_int32), C.c_int32]
    dll.llama_batch_get_one.restype = Batch
    dll.llama_decode.argtypes = [C.c_void_p, Batch]
    dll.llama_decode.restype = C.c_int32
    dll.llama_get_logits_ith.argtypes = [C.c_void_p, C.c_int32]
    dll.llama_get_logits_ith.restype = C.POINTER(C.c_float)

    version = dll.llama_version().decode("utf-8")
    dll.llama_backend_init()
    if not ggml.ggml_backend_load(os.fsencode(engine / "ggml-cpu-haswell.dll")):
        raise RuntimeError("pinned CPU backend did not load")
    if ggml.ggml_backend_reg_count() == 0:
        raise RuntimeError("pinned CPU backend did not register")
    model = None
    context = None
    asked_names = []
    layer_trace = {}
    callback_errors = []
    callback_type = C.CFUNCTYPE(C.c_bool, C.c_void_p, C.c_bool, C.c_void_p)

    @callback_type
    def trace_callback(tensor, ask, _user_data):
        try:
            name = ggml_base.ggml_get_name(tensor).decode("utf-8", errors="replace")
            if ask:
                if len(asked_names) < 200:
                    asked_names.append(name)
                patterns = args.trace_pattern.split(",")
                return args.trace_layers and any(p in name for p in patterns)
            size = ggml_base.ggml_nelements(tensor)
            if size <= 0 or size > 16384:
                return False
            values = ggml_base.ggml_get_data_f32(tensor)
            if not values:
                return False
            layer_trace[name] = [values[index] for index in range(size)]
            return True
        except Exception as error:
            callback_errors.append(str(error))
            return False

    try:
        model_params = dll.llama_model_default_params()
        model_params.n_gpu_layers = 0
        if args.no_repack:
            model_params.use_extra_bufts = False
        model = dll.llama_model_load_from_file(os.fsencode(model_path), model_params)
        if not model:
            raise RuntimeError("llama model load failed")
        context_params = dll.llama_context_default_params()
        context_params.n_ctx = 512
        context_params.n_batch = 32
        context_params.n_ubatch = 32
        context_params.n_threads = 2
        context_params.n_threads_batch = 2
        if args.trace_layers:
            context_params.cb_eval = C.cast(trace_callback, C.c_void_p).value
        context = dll.llama_init_from_model(model, context_params)
        if not context:
            raise RuntimeError("llama context creation failed")
        vocabulary = dll.llama_model_get_vocab(model)
        count = dll.llama_vocab_n_tokens(vocabulary)
        token_ids = [int(part) for part in args.token_id.split(",") if part.strip()]
        if not token_ids:
            raise ValueError("no input token IDs supplied")
        if any(index < 0 or index >= count for index in token_ids):
            raise ValueError("input token ID outside reference vocabulary")
        if any(index < 0 or index >= count for index in args.inspect_ids):
            raise ValueError("inspected token ID outside reference vocabulary")
        for index in token_ids:
            token = (C.c_int32 * 1)(index)
            batch = dll.llama_batch_get_one(token, 1)
            if dll.llama_decode(context, batch) != 0:
                raise RuntimeError(
                    f"reference decode failed; callback errors: {callback_errors}"
                )
        pointer = dll.llama_get_logits_ith(context, -1)
        if not pointer:
            raise RuntimeError("reference logits missing")
        values = [pointer[index] for index in range(count)]
        best = sorted(range(count), key=lambda index: values[index], reverse=True)[:10]
        record = {
            "method": "Pinned llama.cpp b11160 C ABI; one raw token, CPU, 512 context, no sampler; diagnostic only",
            "llama_version": version,
            "model_sha256": MODEL_SHA256,
            "token_id": token_ids,
            "vocabulary_size": count,
            "top10": [{"id": index, "logit": values[index]} for index in best],
            "inspected": {str(index): values[index] for index in args.inspect_ids},
            "model_params_size": C.sizeof(ModelParams),
            "context_params_size": C.sizeof(ContextParams),
            "batch_size": C.sizeof(Batch),
        }
        if args.trace_layers:
            record["asked_node_names_sample"] = asked_names
            record["layer_trace"] = layer_trace
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, indent=2))
    finally:
        if context:
            dll.llama_free(context)
        if model:
            dll.llama_model_free(model)
        dll.llama_backend_free()


if __name__ == "__main__":
    main()
