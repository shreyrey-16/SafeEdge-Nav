# SafeEdge-Nav

**Uncertainty-aware, compute-adaptive collision avoidance using a monocular camera.**

SafeEdge-Nav is a computer vision project that explores how a lightweight model and a larger model can work together to make inference more efficient while maintaining reliable obstacle detection.

The system uses a single RGB camera to classify a scene as **FREE (GO)** or **BLOCKED (STOP)**. It runs on a laptop CPU using ONNX Runtime and does not require an NVIDIA GPU or Jetson board.

## Overview

A small model is fast but may make incorrect predictions. A larger model is generally more accurate but requires more computation.

SafeEdge-Nav uses a two-stage inference pipeline:

```text
             RGB camera frame
                    |
                    v
             Tiny INT8 CNN
                    |
          Is confidence sufficient?
             /             \
           Yes              No
            |                |
            v                v
        GO / STOP       ResNet18 INT8
                              |
                    Is confidence sufficient?
                         /          \
                       Yes           No
                        |             |
                        v             v
                     GO / STOP    SAFE DEFAULT
                                     STOP
```

A lightweight shift detector can also identify inputs that differ from the expected training distribution. Depending on the selected policy, shifted inputs can be escalated to the larger model or stopped immediately.

### Class convention

| Class | Meaning |
|---|---|
| `0` | FREE — GO |
| `1` | BLOCKED — STOP |

**False-GO** occurs when a blocked scene is incorrectly classified as free. This is the most important error to monitor in this project.

## Key Features

- Two-stage inference using Tiny CNN and ResNet18
- INT8 quantized ONNX models
- Confidence-based model escalation
- Uncertainty fallback to STOP
- Lightweight input-shift detection
- Configurable thresholds and shift-handling policies
- Streamlit dashboard for replay and performance analysis
- CPU-based latency and compute measurements

## Final Results

The final baseline uses `tau1 = 0.55` and `tau2 = 0.70`.

| Metric | Tiny INT8 | ResNet18 INT8 | Cascade |
|---|---:|---:|---:|
| Accuracy | 68.2% | 74.0% | 68.6% |
| False-GO | 52.5% | 40.1% | 41.0% |
| False-STOP | 23.9% | 20.7% | 27.8% |
| Average latency | 0.142 ms | 2.264 ms | 0.645 ms |

### Cascade performance

- **Compute saved:** 71.5% compared with always running ResNet18 INT8
- **Frames escalated:** 22.2%
- **Average cascade latency:** 0.645 ms per frame
- **Inference device:** Laptop CPU, ONNX Runtime

The cascade reduces computation by running the larger model only when needed. However, its false-GO rate is slightly higher than the ResNet18-only model. The results therefore demonstrate a compute–accuracy trade-off, not an improvement in safety.

Latency measurements depend on the CPU and runtime environment and should not be interpreted as Jetson or real-world robot performance.

## Dataset and Labeling

The project uses **NYU Depth V2**, an indoor RGB-D dataset.

NYU Depth V2 does not provide collision-avoidance labels. Instead, SafeEdge-Nav derives binary labels from the depth maps.

For each image:

1. A lower-central region is selected as the approximate forward movement corridor.
2. The 10th-percentile depth in this region is calculated.
3. If the depth is below the selected threshold, the scene is labeled BLOCKED; otherwise, it is labeled FREE.

The final dataset uses a **1.5 metre threshold** and is stored locally as:

```text
data/nyu_thr15.npz
```

The classifier receives only RGB images. It learns to reproduce a depth-based labeling rule from camera images.

The dataset was split before crop generation to reduce the risk of near-duplicate frames from the same scene appearing across training, validation, and test sets.

Final split sizes:

| Split | Samples |
|---|---:|
| Training | 8,820 |
| Validation | 1,341 |
| Test | 2,880 |

## Models

### Tiny CNN

A lightweight depthwise-separable convolutional network designed for low computational cost.

### ResNet18

A larger convolutional neural network used as the second-stage model when the tiny model is uncertain.

### Quantization

The final inference models use INT8 quantized ONNX format:

```text
models/onnx/
├── tiny_int8.onnx
└── resnet18_int8.onnx
```

The Tiny INT8 model is approximately 0.04 MB, while the ResNet18 INT8 model is approximately 10.77 MB.

## Installation

Clone the repository:

```powershell
git clone https://github.com/shreyrey-16/SafeEdge-Nav.git
cd SafeEdge-Nav
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Running the Dashboard

Start the Streamlit application:

```powershell
streamlit run app.py
```

The dashboard provides controls for inference thresholds and shift policies, along with replay and performance information.

The repository includes the final ONNX inference models and summarized results. The original NYU dataset and cached replay arrays are not included because of their size. Full dataset replay or regeneration of cached results requires preparing the dataset and running the relevant project pipeline locally.

## Repository Structure

```text
SafeEdge-Nav/
├── app.py
├── run_all.py
├── requirements.txt
├── safeedge/
│   ├── models.py
│   ├── train.py
│   ├── export.py
│   ├── benchmark.py
│   ├── evaluate.py
│   ├── calibration.py
│   ├── cascade.py
│   ├── infer.py
│   └── report.py
├── scripts/
│   └── prepare_nyu.py
├── models/
│   └── onnx/
│       ├── tiny_int8.onnx
│       └── resnet18_int8.onnx
├── pages/
│   └── 1_Model_Metrics.py
├── docs/
│   └── JETSON_DEPLOYMENT.md
└── results/
    ├── RESULTS.md
    ├── cascade.json
    ├── benchmark.csv
    ├── cascade_table.csv
    └── plots
```

## Limitations

- This is a software prototype, not a deployed physical collision-avoidance system.
- Labels are derived from depth maps and do not represent real collision outcomes.
- All reported latency measurements were obtained on a laptop CPU using ONNX Runtime.
- No Jetson or TensorRT deployment measurements are included.
- Synthetic image corruptions approximate distribution shift but do not replace real-world testing.
- The cascade still has a substantial false-GO rate and is not safety-certified.
- The STOP fallback is a software decision and does not guarantee that a physical robot will stop.

## Future Work

- Evaluate on real robot or mobile-platform camera data.
- Test on embedded hardware such as NVIDIA Jetson.
- Improve false-GO detection under low light, blur, and distribution shift.
- Explore more reliable uncertainty estimation and shift detection.
- Measure power consumption and end-to-end system latency.

