# SafeEdge-Nav
**Uncertainty-aware, compute-adaptive collision avoidance from a single camera, built for the edge.**
UCS671 – Edge AI and Robotics: Embedded Vision. Runs entirely on a laptop CPU (no NVIDIA GPU, no Jetson needed).

## The problem
A small robot, delivery cart or wheelchair has a weak processor and a hard safety requirement. A tiny model is fast
but can be confidently wrong; a big model is accurate but too slow to run on every frame. SafeEdge-Nav studies how to get
both, and what happens to safety when the camera input drifts from the training data (noise, blur, low light, fog).

## System
```
camera frame ──► tiny INT8 CNN (every frame, ~0.1 ms)
                    │  confident?  ──yes──► GO / STOP
                    │  no
                    ▼
              big INT8 model (ResNet18)
                    │  confident?  ──yes──► GO / STOP
                    │  no
                    ▼
                 SAFE DEFAULT: STOP

shift detector (cheap image statistics): input looks unlike training data ─► escalate, or STOP immediately
```
Class convention: `0 = FREE (go)`, `1 = BLOCKED (stop)`. **False-go** (blocked scene predicted free) is the dangerous error
and is the headline safety metric.

## Research questions this repo answers with experiments
1. Does INT8 quantisation change **calibration** (ECE), not just accuracy? (`results/variants.csv`, reliability plots)
2. How much compute does the cascade save versus always running the big model, at an equal false-go budget? (`results/tradeoff.png`)
3. Is softmax confidence a reliable trigger under distribution shift? Does a cheap shift detector help, and what does it cost
   in unnecessary stops? (`results/robustness.png`, `results/cascade_table.csv`)
4. (Optional, `--kd`) Does knowledge distillation from the big model improve the tiny one?

## Edge AI concepts covered (syllabus mapping)
| Syllabus topic | Where |
|---|---|
| End-to-end pipeline, data collection → deployment | `scripts/prepare_nyu.py` → `train` → `export` → `benchmark` → `evaluate` → `cascade` → `app.py` |
| Collision avoidance (stop/go classifier) | `safeedge/models.py`, `train.py` |
| Transfer learning | `--pretrained` ResNet18 fine-tuning |
| Model optimisation (TensorRT-style) | `export.py`: ONNX + INT8 static post-training quantisation (QDQ) |
| Inference runtimes / benchmarking | `benchmark.py`: ONNX Runtime, batch 1, **1 CPU thread** to mimic a weak device; latency, FPS, size, peak RAM, MACs |
| Lightweight architectures | depthwise-separable `TinyNet` (~10k params) vs ResNet18 (11M) |
| Knowledge distillation | `train.py --teacher` |
| Jetson architecture and deployment | `docs/JETSON_DEPLOYMENT.md` (analysis; not measured, see limitations) |
| Simulation / real-time | `app.py` replays frames or a video through the cascade live |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 0) Smoke test (synthetic data, ~5 minutes): proves the pipeline works. DO NOT report these numbers.
python run_all.py --smoke

# 1) Real data: NYU Depth V2 (indoor RGB-D, ~2.8 GB one-off download)
python scripts/prepare_nyu.py --download --out data/nyu_crops.npz
#    check the printed blocked-share; if far from ~30-60%, adjust --thr (metres) and re-run

# 2) Full run on real data
python run_all.py --data data/nyu_crops.npz --pretrained --epochs-tiny 30 --epochs-big 6 --kd

# 3) Dashboard
streamlit run app.py
```
Outputs land in `results/` (`RESULTS.md` has ready-to-paste tables; PNG figures for the report).
If the official download link is down, download `nyu_depth_v2_labeled.mat` from the dataset page
(https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) into `data/` and pass `--mat`.

## How the labels are made (be upfront about this in the viva)
NYU Depth V2 has no collision labels. For each (cropped) image we look at the lower-central "driving corridor" of the depth
map; if the 10th-percentile depth there is closer than `--thr` metres (default 1.0) the scene is BLOCKED. The classifier sees
only RGB, so the task is: *reproduce a depth-based safety rule from a single camera*. Train/val/test are split by contiguous
image blocks so near-duplicate frames of one scene never appear in two splits.

## Repo layout
```
run_all.py            one command for the whole pipeline
app.py                Streamlit dashboard (thresholds, shift policy, live latency)
scripts/prepare_nyu.py
safeedge/  data.py models.py train.py export.py benchmark.py evaluate.py calibration.py cascade.py report.py infer.py
docs/      JETSON_DEPLOYMENT.md  VIVA_CHEATSHEET.md
results/   generated tables + figures
```

## Training notes: baseline vs improved
The first training run (validation-loss checkpointing, mild augmentation) overfits: the saved checkpoints can be near-constant
"always GO" predictors. The improved defaults are: checkpoint chosen by `balanced accuracy - 0.25 x false-go`, stronger
augmentation (translation, per-channel gain), higher weight decay, a lower learning rate for fine-tuning, and an optional
`--margin M` that drops ambiguous TRAIN crops whose corridor depth is within M metres of the label threshold (val/test are
never filtered, so reported numbers stay honest). Reproduce the old baseline with `--aug mild --select loss`. Report both.

## Honest limitations (put these in your report)
- **No Jetson/TensorRT measurements.** All timings are ONNX Runtime on a laptop CPU, one thread. They are proxies; the Jetson
  part is an analysis. Energy is not measured.
- **Depth-derived labels**, not real collision outcomes. Results show how well a camera-only model matches a depth rule.
- **Corruptions are synthetic** (noise, blur, darkening, fog) at one severity; they approximate, not replace, real domain shift.
- Quantisation can behave unexpectedly on very small depthwise networks: in the smoke test the INT8 tiny model was *not* faster
  or much smaller than FP32 (Q/DQ overhead). Report whatever you measure and explain it; that is a legitimate finding.
- Latency numbers vary by machine; always quote the CPU model and thread count.

## Marks checklist (from the course sheet)
- [ ] Public GitHub repo with this README and exact run commands (instructions + git link: 2)
- [ ] Full pipeline implemented, edge optimisation *measured* (implementation: 8)
- [ ] Results tables/plots + honest analysis (IR: 5)
- [ ] Viva prep: `docs/VIVA_CHEATSHEET.md` (viva: 5)
