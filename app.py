"""SafeEdge-Nav dashboard.   streamlit run app.py
Replays test images or an uploaded video through the INT8 cascade and shows decision, confidence, latency."""
import json, tempfile, time
from pathlib import Path
import numpy as np
import cv2
import streamlit as st
from safeedge.infer import session
from safeedge.calibration import softmax
from safeedge.data import prep_frame, load_npz, corrupt, CORRUPTIONS, shift_features, shift_score

st.set_page_config(page_title="SafeEdge-Nav", layout="wide")
st.title("SafeEdge-Nav: uncertainty-aware, compute-adaptive collision avoidance")

R = Path("results")
if not (R / "cascade.json").exists():
    st.error("Run the pipeline first:  python run_all.py ...  (needs results/cascade.json)"); st.stop()
cj = json.loads((R / "cascade.json").read_text())
T = json.loads((R / "calibration.json").read_text())
SH = json.loads((R / "shift.json").read_text())


@st.cache_resource
def sessions():
    return session(f"models/onnx/{cj['small']}.onnx"), session(f"models/onnx/{cj['big']}.onnx")


def find_dataset():
    """Replay images must come from the SAME dataset (same label rule) the results were computed on.
    evaluate.py saved results/labels.npz; use the data/*.npz whose y_test matches it."""
    cands = sorted(Path("data").glob("*.npz"))
    lab = R / "labels.npz"
    ref = np.load(lab)["y_test"] if lab.exists() else None
    for p_ in cands:
        try:
            y = np.load(p_)["y_test"]
        except Exception:
            continue
        if ref is not None and y.shape == ref.shape and (y == ref).all():
            return str(p_)
    return None


s_small, s_big = sessions()
DATA = find_dataset()
st.sidebar.header("Cascade thresholds")
tau1 = st.sidebar.slider("tau1: small-model confidence to accept", 0.5, 1.0, float(min(cj["tau1"], 1.0)), 0.01)
tau2 = st.sidebar.slider("tau2: big-model confidence before safe-STOP", 0.5, 1.0, float(cj["tau2"]), 0.01)
policy = st.sidebar.selectbox("Shift policy", ["none", "escalate", "stop"], index=1,
                              help="what to do when the input statistics look unlike the training data")
if DATA:
    st.sidebar.caption(f"Replay data: {DATA}")
else:
    st.sidebar.warning("No file in data/ matches the labels used for evaluation, so test-set replay is disabled. "
                       "Upload a video instead, or rebuild the dataset with scripts/prepare_nyu.py.")
src = st.sidebar.radio("Input", ["Test-set replay", "Upload video"])
shift = st.sidebar.selectbox("Simulate shift", ["clean"] + CORRUPTIONS) if src == "Test-set replay" else "clean"
n = st.sidebar.slider("frames", 20, 400, 200)
go = st.sidebar.button("Run")


def decide(raw):
    frame_nchw = prep_frame(raw)
    score = float(shift_score(shift_features(cv2.resize(raw, (96, 96), interpolation=cv2.INTER_AREA)[None]),
                              np.array(SH["mean"]), np.array(SH["std"]))[0])
    flagged = score > SH["thr"]
    t0 = time.perf_counter()
    ls = s_small.run(None, {"input": frame_nchw})[0]
    t_s = (time.perf_counter() - t0) * 1e3
    p = softmax(ls.astype(np.float64) / T[cj["small"]])[0]
    if flagged and policy == "stop":
        return 1, float(p.max()), "SHIFT-STOP", t_s, False
    if p.max() >= tau1 and not (flagged and policy == "escalate"):
        return int(p.argmax()), float(p.max()), "small", t_s, False
    t1 = time.perf_counter()
    lb = s_big.run(None, {"input": frame_nchw})[0]
    t_b = (time.perf_counter() - t1) * 1e3
    pb = softmax(lb.astype(np.float64) / T[cj["big"]])[0]
    if pb.max() < tau2:
        return 1, float(pb.max()), "SAFE-STOP", t_s + t_b, True
    return int(pb.argmax()), float(pb.max()), "big", t_s + t_b, True


def frames():
    if src == "Test-set replay":
        if not DATA:
            st.info("Test-set replay needs the matching dataset in data/."); return
        d = load_npz(DATA)
        xs, ys = corrupt(d["x_test"], shift), d["y_test"]
        for i in np.random.default_rng(0).permutation(len(xs))[:n]:
            yield cv2.resize(xs[i], (240, 240), interpolation=cv2.INTER_NEAREST), xs[i], int(ys[i])
    else:
        up = st.sidebar.file_uploader("video", type=["mp4", "avi", "mov"])
        if up is None: st.info("Upload a video, then press Run."); return
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4"); tmp.write(up.read()); tmp.close()
        cap = cv2.VideoCapture(tmp.name); k = 0
        while k < n:
            ok, bgr = cap.read()
            if not ok: break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yield cv2.resize(rgb, (320, 240)), rgb, None; k += 1


if go:
    c1, c2 = st.columns([1, 1]); img_box, info_box = c1.empty(), c2.empty()
    chart = st.empty(); lat_hist, rows = [], []
    for disp, raw, truth in frames():
        pred, conf, who, lat, esc = decide(raw)
        label = "STOP" if pred == 1 else "GO"
        col = "red" if pred == 1 else "green"
        try:
            img_box.image(disp, caption=f"decision: {label}", width="stretch")
        except TypeError:  # older Streamlit
            img_box.image(disp, caption=f"decision: {label}", use_container_width=True)
        info_box.markdown(f"### :{col}[{label}]\n- decided by: **{who}**\n- confidence: **{conf:.2f}**\n- latency: **{lat:.2f} ms**"
                          + (f"\n- ground truth: **{'STOP' if truth else 'GO'}**" if truth is not None else ""))
        lat_hist.append(lat); rows.append((pred, truth, esc, who in ("SAFE-STOP", "SHIFT-STOP")))
        chart.line_chart({"latency (ms)": lat_hist})
    a = np.array([(r[0], -1 if r[1] is None else r[1], r[2], r[3]) for r in rows])
    st.subheader("Run summary")
    st.write(f"frames: {len(a)} | escalated to big model: {a[:,2].mean()*100:.1f}% | safe-stops: {a[:,3].mean()*100:.1f}% | "
             f"mean latency: {np.mean(lat_hist):.2f} ms")
    if (a[:, 1] >= 0).all():
        blocked = a[:, 1] == 1
        nb = int(blocked.sum())
        if nb:
            missed = int((a[blocked, 0] == 0).sum())
            st.write(f"false-go on this run: {missed} of {nb} blocked frames missed ({100*missed/nb:.1f}%). "
                     "Short runs are noisy: use 200+ frames, and see the Model Metrics page for the full test-set numbers.")
        else:
            st.write("No blocked frames in this run, so false-go is undefined. Try more frames.")