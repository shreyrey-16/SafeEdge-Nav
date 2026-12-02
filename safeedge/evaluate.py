"""Evaluate every exported ONNX variant (FP32 vs INT8): accuracy, false-go rate, calibration (ECE before/after
temperature scaling) and robustness under corruptions. Saves logits for the cascade analysis."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import load_npz, to_nchw, corrupt, CORRUPTIONS, shift_features, shift_score
from .infer import session, run_logits
from .calibration import softmax, ece, nll, fit_temperature, reliability


def metrics(logits, y, T=1.0):
    p = softmax(logits / T)
    pred = p.argmax(1)
    blocked, free = y == 1, y == 0
    tp = ((pred == 1) & blocked).sum(); fp = ((pred == 1) & free).sum(); fn = ((pred == 0) & blocked).sum()
    return dict(acc=float((pred == y).mean()),
                f1_blocked=float(2 * tp / (2 * tp + fp + fn + 1e-9)),
                false_go=float((pred[blocked] == 0).mean()) if blocked.any() else float("nan"),
                false_stop=float((pred[free] == 1).mean()) if free.any() else float("nan"),
                nll=nll(logits, y, T), ece=ece(p, y), mean_conf=float(p.max(1).mean()))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--onnx-dir", default="models/onnx")
    ap.add_argument("--out", default="results")
    ap.add_argument("--severity", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--shift-pct", type=float, default=99.0, help="shift threshold = this percentile of clean validation scores")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(exist_ok=True)
    d = load_npz(a.data)
    yv, yt = d["y_val"], d["y_test"]
    xv = to_nchw(d["x_val"])
    conds = ["clean"] + CORRUPTIONS
    xt_u8 = {c: corrupt(d["x_test"], c, a.severity) for c in conds}
    xt = {c: to_nchw(v) for c, v in xt_u8.items()}

    # distribution-shift detector: fit on (a subset of) train, threshold on clean validation
    sub = d["x_train"][np.random.default_rng(0).choice(len(d["x_train"]), min(2000, len(d["x_train"])), replace=False)]
    f_tr = shift_features(sub)
    s_mean, s_std = f_tr.mean(0), f_tr.std(0) + 1e-6
    sv = shift_score(shift_features(d["x_val"]), s_mean, s_std)
    s_thr = float(np.percentile(sv, a.shift_pct))
    (out / "shift.json").write_text(json.dumps(dict(mean=s_mean.tolist(), std=s_std.tolist(), thr=s_thr, pct=a.shift_pct), indent=1))

    keys = sorted(p.stem for p in Path(a.onnx_dir).glob("*.onnx"))
    logits, temps, var_rows, cor_rows = {}, {}, [], []
    for k in keys:
        sess = session(Path(a.onnx_dir) / f"{k}.onnx", a.threads)
        lv = run_logits(sess, xv)
        T = fit_temperature(lv, yv)
        temps[k] = T
        logits[f"{k}__val"] = lv
        for c in conds:
            lt = run_logits(sess, xt[c])
            logits[f"{k}__{c}"] = lt
            m_cal = metrics(lt, yt, T)
            cor_rows.append(dict(model=k, condition=c, acc=m_cal["acc"], false_go=m_cal["false_go"],
                                 false_stop=m_cal["false_stop"], ece_calibrated=m_cal["ece"], mean_conf=m_cal["mean_conf"]))
            if c == "clean":
                m_raw = metrics(lt, yt, 1.0)
                base, var = k.rsplit("_", 1)
                var_rows.append(dict(model=base, variant=var, acc=m_raw["acc"], f1_blocked=m_raw["f1_blocked"],
                                     false_go=m_raw["false_go"], false_stop=m_raw["false_stop"],
                                     nll_raw=m_raw["nll"], ece_raw=m_raw["ece"], temperature=T,
                                     nll_cal=m_cal["nll"], ece_cal=m_cal["ece"]))
        v = var_rows[-1]
        print(f"[eval] {k:<20} acc {v['acc']:.3f} false-go {v['false_go']:.3f} ECE raw {v['ece_raw']:.3f} -> cal {v['ece_cal']:.3f} (T={T:.2f})")

    logits["shift__val"] = sv
    for c in conds:
        logits[f"shift__{c}"] = shift_score(shift_features(xt_u8[c]), s_mean, s_std)
        print(f"[shift] {c:<6} flagged {100*(logits[f'shift__{c}'] > s_thr).mean():5.1f}% of test frames (thr {s_thr:.2f})")
    np.savez_compressed(out / "logits.npz", **logits)
    np.savez_compressed(out / "labels.npz", y_val=yv, y_test=yt)
    (out / "calibration.json").write_text(json.dumps(temps, indent=1))
    write_csv(out / "variants.csv", var_rows)
    write_csv(out / "corruption.csv", cor_rows)

    # Reliability diagrams: FP32 vs INT8, raw vs temperature-scaled
    for base in sorted({k.rsplit("_", 1)[0] for k in keys}):
        fig, ax = plt.subplots(1, 2, figsize=(9, 4))
        for j, (title, cal) in enumerate((("raw softmax", False), ("temperature-scaled", True))):
            ax[j].plot([0, 1], [0, 1], "k--", lw=1)
            for var, col in (("fp32", "tab:blue"), ("int8", "tab:red")):
                k = f"{base}_{var}"
                if k not in temps: continue
                p = softmax(logits[f"{k}__clean"] / (temps[k] if cal else 1.0))
                xs, ys = reliability(p, yt)
                ax[j].plot(xs, ys, "o-", color=col, label=var.upper())
            ax[j].set_title(f"{base}: {title}"); ax[j].set_xlabel("confidence"); ax[j].set_ylabel("accuracy"); ax[j].legend()
        fig.tight_layout(); fig.savefig(out / f"reliability_{base}.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
