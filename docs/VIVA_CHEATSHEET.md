# Viva cheat sheet (answer in 2-3 sentences each)

**What problem does it solve?** Safe obstacle avoidance from one camera on a weak processor: fast when the scene is easy,
more careful when it is not, and a safe default (stop) when still unsure.

**Why a cascade?** A tiny model handles most frames cheaply; the big model runs only when the tiny one is unsure. Average
compute drops while the dangerous-error rate stays within a budget. (Quote the compute-saved number from `cascade.json`.)

**Why is STOP the safe default?** The two errors are not equal: a false-go can cause a collision, a false-stop only costs time.
That is why the training loss weights the BLOCKED class and why we report false-go separately from accuracy.

**Why calibration / temperature scaling?** The cascade thresholds on confidence, so confidence must mean something. Quantisation
can change it, so we measure ECE before and after INT8 and fix it with one temperature parameter fitted on validation data.

**Why did confidence fail under noise/blur/dark?** Neural nets can be confidently wrong on inputs unlike the training data.
Confidence alone cannot see that, so a cheap input-statistics shift detector is added and two policies are compared:
escalate (more compute, still some errors) vs stop (no false-go, many needless stops). Quote the trade-off from the table.

**Why ONNX / INT8?** ONNX is the portable interchange format; INT8 shrinks the model and can speed up inference on supporting
hardware. We measured rather than assumed the benefit.

**Why one CPU thread?** To mimic a weak embedded device and make latency comparisons fair.

**Where do the labels come from?** Derived from NYU Depth V2 depth maps (closest 10th-percentile depth in the driving corridor
below a threshold = blocked). The model must reproduce that rule from RGB only. Limitation: not real collision outcomes.

**Can you run this on a Jetson?** Not measured here. Path: ONNX -> TensorRT engine (FP16, INT8 where supported); see
`docs/JETSON_DEPLOYMENT.md`. Laptop numbers are proxies.

**What would you do next?** Real robot/video data, stronger shift detection (feature-space distances), per-class thresholds,
measure on an actual Jetson, energy per inference.
