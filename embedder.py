"""The local embedding model: all-MiniLM-L6-v2 on ONNX Runtime, 384 numbers per text."""

import os
import threading

import numpy as np

from download_model import FOLDER

_model = None
_loading = threading.Lock()


def _load():
    global _model
    with _loading:
        if _model is None:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(os.path.join(FOLDER, "tokenizer.json"))
            tokenizer.enable_truncation(256)  # the model's limit
            # One thread and no memory reserve: the server has 0.1 CPU and 512 MB.
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = options.enable_mem_pattern = False
            session = ort.InferenceSession(
                os.path.join(FOLDER, "model.onnx"), options, providers=["CPUExecutionProvider"])
            _model = tokenizer, session
    return _model


def embed(text):
    """Return the vector as text for Postgres. One text at a time was the fastest."""
    tokenizer, session = _model or _load()
    encoded = tokenizer.encode(text)
    ids = np.array([encoded.ids], dtype=np.int64)
    mask = np.array([encoded.attention_mask], dtype=np.int64)
    hidden = session.run(
        None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0][0]
    # Mean over all words, then length 1 (as in the original model).
    vector = hidden.mean(axis=0)
    vector /= np.linalg.norm(vector)
    return "[" + ",".join(f"{x:.6g}" for x in vector) + "]"
