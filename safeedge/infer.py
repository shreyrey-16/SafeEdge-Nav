"""ONNX Runtime helpers (no torch import, so benchmark processes stay lean)."""
import numpy as np
import onnxruntime as ort


def session(path, threads=1):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def run_logits(sess, x_nchw, bs=128):
    outs = [sess.run(None, {"input": x_nchw[i:i + bs]})[0] for i in range(0, len(x_nchw), bs)]
    return np.concatenate(outs).astype(np.float64)
