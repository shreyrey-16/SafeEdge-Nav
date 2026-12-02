# Deploying SafeEdge-Nav on a Jetson (analysis, not measured)

You cannot measure Jetson performance on a laptop. State this clearly. What you *can* do is describe the deployment path
and estimate feasibility from quantities you did measure (model size, MACs, peak RAM). Verify commands against the current
JetPack / TensorRT documentation for your board before quoting them.

## Path
1. Take `models/onnx/<name>_fp32.onnx` (static input 1x3x96x96, dynamic batch, normalisation baked in).
2. Build a TensorRT engine on the device, e.g.
   `trtexec --onnx=tiny_fp32.onnx --saveEngine=tiny_fp16.engine --fp16`
   For INT8, TensorRT needs calibration data (an INT8 calibrator over a few hundred representative frames) or a QDQ model.
3. Run with the same cascade logic as `app.py` (tiny engine on every frame, big engine only on escalation).
4. Package as an NGC/JetPack-based container for reproducible deployment.

## Hardware caveat to mention in the viva
Check the exact Jetson model: the original Jetson Nano GPU (Maxwell) is generally used with FP16/FP32 and does not give
fast INT8; newer Jetsons (Xavier/Orin) support INT8 and DLA. Quantisation benefits depend on the target hardware, which is
exactly why the repo benchmarks FP32 vs INT8 instead of assuming a speed-up.

## Feasibility estimate from your measurements
| Quantity (from `results/benchmark.csv`) | Why it matters on a Jetson |
|---|---|
| Model size (KB) | flash/RAM footprint; tiny model is KB-scale, ResNet18 is tens of MB |
| MACs (M) | proxy for compute per frame; compare against device throughput |
| Peak RAM (MB) | must fit alongside the OS/camera pipeline |
| Cascade escalation rate | average compute = tiny + escalation_rate x big |
