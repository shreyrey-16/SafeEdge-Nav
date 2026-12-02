"""SafeEdge-Nav: model metrics page (Streamlit multipage; lives in pages/ next to app.py).
Everything shown is read from results/ (written by evaluate / benchmark / cascade). Nothing is hard-coded."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SafeEdge-Nav: model metrics", layout="wide")
R = Path("results")
st.title("Model metrics and evaluation")
st.caption("All numbers are measured on the held-out NYU Depth V2 test split (labels derived from depth: BLOCKED if the "
           "closest 10% of the driving corridor is nearer than the threshold). Latency is a laptop CPU, 1 thread, batch 1: "
           "a proxy for an edge device, not a Jetson measurement.")

with st.expander("What do these metrics mean?"):
    st.markdown("""
- **False-go**: the scene was BLOCKED but the system said GO. This is the dangerous error.
- **False-stop**: the scene was FREE but the system said STOP. Safe, but the robot loses time.
- **Balanced accuracy** = 1 - (false-go + false-stop) / 2. A model that always says GO scores 0.50.
- **ECE** (calibration error): do confidence numbers match reality? Lower is better. *Calibrated* = after temperature scaling.
- **Escalated**: share of frames sent from the small model to the big model. **Compute saved**: latency saved vs always running the big model.
- Always read false-go **together with** false-stop: "always STOP" has zero false-go and is useless.
""")


def show_df(styler):
    try:
        st.dataframe(styler, width="stretch", hide_index=True)
    except TypeError:                      # older Streamlit
        st.dataframe(styler, use_container_width=True, hide_index=True)


def load(name):
    p = R / name
    return pd.read_csv(p) if p.exists() else None


def img(name, caption=None):
    p = R / name
    if p.exists():
        st.image(str(p), caption=caption)


var, bench, casc = load("variants.csv"), load("benchmark.csv"), load("cascade_table.csv")
if var is None or bench is None or casc is None:
    st.error("results/ is incomplete. Run the pipeline (evaluate, benchmark, cascade) first."); st.stop()

# ---------------- 1. model comparison ----------------
st.header("1. Model comparison (clean test set)")
v = var.copy()
v["balanced_acc"] = 1 - (v["false_go"] + v["false_stop"]) / 2
v = v[["model", "variant", "acc", "balanced_acc", "false_go", "false_stop", "ece_raw", "ece_cal"]]
v.columns = ["model", "precision", "accuracy", "balanced acc", "false-go", "false-stop", "ECE (raw)", "ECE (calibrated)"]
show_df(v.style.format({c: "{:.3f}" for c in v.columns[2:]}))
st.caption("fp32 = full precision, int8 = quantised. Accuracy alone is misleading when classes are imbalanced: use balanced accuracy.")

# ---------------- 2. edge performance ----------------
st.header("2. Edge performance and quantisation")
b = bench.copy()
b["size (MB)"] = b["size_kb"] / 1024
b = b[["model", "params", "macs_M", "size (MB)", "lat_mean_ms", "lat_p95_ms", "fps", "peak_ram_mb"]]
b.columns = ["model", "parameters", "MACs (M)", "size (MB)", "latency (ms)", "p95 latency (ms)", "FPS", "peak RAM (MB)"]
show_df(b.style.format({"parameters": "{:,.0f}", "MACs (M)": "{:.1f}", "size (MB)": "{:.2f}", "latency (ms)": "{:.3f}",
                             "p95 latency (ms)": "{:.3f}", "FPS": "{:.0f}", "peak RAM (MB)": "{:.1f}"}))
st.bar_chart(b.set_index("model")["latency (ms)"])
st.caption("Bars: latency per frame in ms (lower is faster).")
st.caption("INT8 gives a large win for ResNet18. For very small or depthwise-heavy networks the quantise/dequantise overhead "
           "can cancel the gain, so always measure instead of assuming.")

# ---------------- 3. cascade ----------------
st.header("3. Adaptive cascade vs single models")
cj_path = R / "cascade.json"
if cj_path.exists():
    cj = json.loads(cj_path.read_text())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Compute saved vs big-only", f"{cj['compute_saved_vs_big_pct']:.1f}%")
    c2.metric("Escalated to big model", f"{100*cj['cascade']['frac_escalated']:.1f}%")
    c3.metric("False-go: cascade / big-only", f"{100*cj['cascade']['false_go']:.1f}% / {100*cj['big_only']['false_go']:.1f}%")
    c4.metric("False-stop: cascade / big-only", f"{100*cj['cascade']['false_stop']:.1f}% / {100*cj['big_only']['false_stop']:.1f}%")
    st.caption(f"Small model: {cj['small']}, big model: {cj['big']}. Thresholds chosen on the validation split: "
               f"tau1 = {cj['tau1']:.2f}, tau2 = {cj['tau2']}. If 'escalated' is 0%, the cascade is just the small model alone.")
clean = casc[casc["condition"] == "clean"].drop(columns=["condition"])
show_df(clean.style.format({c: "{:.3f}" for c in clean.columns[1:]}))
img("tradeoff.png", "Safety vs compute trade-off. Read it together with false-stop.")

# ---------------- 4. robustness ----------------
st.header("4. Robustness under distribution shift")
cond = st.selectbox("Condition (severity 2)", list(casc["condition"].unique()), index=0)
t = casc[casc["condition"] == cond].drop(columns=["condition"])
show_df(t.style.format({c: "{:.3f}" for c in t.columns[1:]}))
img("robustness.png", "False-go (left) and false-stop (right) per system and condition.")
st.caption("'shift_stop' policies look perfectly safe under blur only because they stop on everything (100% false-stop).")

# ---------------- 5. calibration ----------------
st.header("5. Confidence calibration")
rel = sorted(R.glob("reliability_*.png"))
if rel:
    cols = st.columns(len(rel))
    for col, p in zip(cols, rel):
        col.image(str(p), caption=p.stem.replace("reliability_", ""))
st.caption("Points on the dashed diagonal mean the model's confidence matches how often it is right.")
