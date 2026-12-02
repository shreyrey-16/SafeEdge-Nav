"""Export checkpoints to ONNX (FP32) and quantise to INT8 (static post-training quantisation, QDQ format)."""
import argparse, logging, warnings
from pathlib import Path
import numpy as np
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_static)
from .data import load_npz, to_nchw
from .models import load_model


warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.getLogger().setLevel(logging.ERROR)


class _Reader(CalibrationDataReader):
    def __init__(self, x):
        self.it = iter([{"input": x[i:i + 1]} for i in range(len(x))])

    def get_next(self):
        return next(self.it, None)


def export_one(ckpt, calib_x, outdir):
    name = Path(ckpt).stem
    model, _ = load_model(ckpt)
    fp32 = Path(outdir) / f"{name}_fp32.onnx"
    int8 = Path(outdir) / f"{name}_int8.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, 96, 96), str(fp32), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    quantize_static(str(fp32), str(int8), _Reader(calib_x), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    print(f"[export] {name}: fp32 {fp32.stat().st_size/1024:.1f} KB -> int8 {int8.stat().st_size/1024:.1f} KB")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", default="models")
    ap.add_argument("--outdir", default="models/onnx")
    ap.add_argument("--n-calib", type=int, default=200)
    a = ap.parse_args(argv)
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    d = load_npz(a.data)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(d["x_train"]), min(a.n_calib, len(d["x_train"])), replace=False)
    calib = to_nchw(d["x_train"][idx])
    for ck in sorted(Path(a.models).glob("*.pt")):
        export_one(ck, calib, a.outdir)


if __name__ == "__main__":
    main()
