"""Uncertainty-aware cascade: tiny INT8 model on every frame -> escalate to the big model when unsure ->
if STILL unsure, take the safe default (STOP). Simulated offline from saved logits + measured latencies."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .calibration import softmax
from .data import CORRUPTIONS


def run_cascade(ls, lb, Ts, Tb, t1, t2, y, lat_s, lat_b, flag=None, policy="none"):
    """flag: boolean 'input looks shifted' per frame. policy: none | escalate (send flagged frames to the big
    model) | stop (flagged frames take the safe default immediately, no escalation)."""
    ps, pb = softmax(ls / Ts), softmax(lb / Tb)
    cs, pred_s = ps.max(1), ps.argmax(1)
    cb, pred_b = pb.max(1), pb.argmax(1)
    esc = cs < t1
    if flag is not None and policy == "escalate":
        esc = esc | flag
    if flag is not None and policy == "stop":
        esc = esc & ~flag
    pred = np.where(esc, pred_b, pred_s)
    safe = esc & (cb < t2)
    if flag is not None and policy == "stop":
        safe = safe | flag
    pred = np.where(safe, 1, pred)
    return summarise(pred, y, esc.mean(), safe.mean(), lat_s + esc.mean() * lat_b)


def single(logits, T, y, lat):
    return summarise(softmax(logits / T).argmax(1), y, 0.0, 0.0, lat)


def summarise(pred, y, frac_esc, frac_safe, lat):
    blocked = y == 1
    return dict(false_go=float((pred[blocked] == 0).mean()), false_stop=float((pred[~blocked] == 1).mean()),
                acc=float((pred == y).mean()), frac_escalated=float(frac_esc), frac_safe_stop=float(frac_safe),
                avg_latency_ms=float(lat))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--small", default="tiny_int8")
    ap.add_argument("--big", default="resnet18_int8")
    ap.add_argument("--tau2", type=float, default=0.7, help="min confidence of the big model before safe-stop")
    ap.add_argument("--target-fgr", type=float, default=None,
                    help="false-go budget on validation (default: big-only val false-go + 0.01)")
    a = ap.parse_args(argv)
    R = Path(a.results)
    L = np.load(R / "logits.npz")
    T = json.loads((R / "calibration.json").read_text())
    with open(R / "benchmark.csv") as f:
        lat = {r["model"]: float(r["lat_mean_ms"]) for r in csv.DictReader(f)}
    ls_, lb_ = lat[a.small], lat[a.big]
    yv = np.load(R / "labels.npz")["y_val"]; yt = np.load(R / "labels.npz")["y_test"]
    Ts, Tb = T[a.small], T[a.big]

    grid = np.concatenate([np.linspace(0.5, 1.0, 51), [1.01]])
    def sweep(cond, y):
        return [run_cascade(L[f"{a.small}__{cond}"], L[f"{a.big}__{cond}"], Ts, Tb, t1, a.tau2, y, ls_, lb_) for t1 in grid]

    # choose tau1 on VALIDATION, report on TEST
    val = [run_cascade(L[f"{a.small}__val"], L[f"{a.big}__val"], Ts, Tb, t1, a.tau2, yv, ls_, lb_) for t1 in grid]
    big_val = single(L[f"{a.big}__val"], Tb, yv, lb_)
    target = a.target_fgr if a.target_fgr is not None else big_val["false_go"] + 0.01
    # Also constrain false-stop so the selector cannot choose a model that
    # achieves a low false-go rate simply by predicting STOP too often.
    target_fsr = big_val["false_stop"] + 0.01

    ok = [
        i for i, r in enumerate(val)
        if r["false_go"] <= target and r["false_stop"] <= target_fsr
    ]

    if ok:
        # Among operating points meeting BOTH validation error budgets,
        # choose the one with the lowest measured expected latency.
        best = min(ok, key=lambda i: val[i]["avg_latency_ms"])
        selection = "both error limits satisfied"
    else:
        # If no threshold meets both limits, choose the least-violating
        # operating point; use latency only as a tie-breaker.
        penalties = [
            max(0.0, r["false_go"] - target)
            + max(0.0, r["false_stop"] - target_fsr)
            for r in val
        ]
        best = min(
            range(len(penalties)),
            key=lambda i: (penalties[i], val[i]["avg_latency_ms"])
        )
        selection = "no point met both limits; least-violating point selected"

    tau1 = float(grid[best])
    chosen_val = val[best]
    print(
        f"[cascade] tau1={tau1:.2f} tau2={a.tau2} "
        f"(val false-go target {target:.3f}; false-stop target {target_fsr:.3f}; "
        f"big-only val false-go {big_val['false_go']:.3f}; "
        f"big-only val false-stop {big_val['false_stop']:.3f})"
    )
    print(
        f"[cascade] validation operating point: false-go={chosen_val['false_go']:.3f}, "
        f"false-stop={chosen_val['false_stop']:.3f}, "
        f"escalated={chosen_val['frac_escalated']:.1%}; {selection}"
    )

    sh = json.loads((R / "shift.json").read_text())
    rows, summary = [], {}
    for cond in ["clean"] + CORRUPTIONS:
        y = yt
        small = single(L[f"{a.small}__{cond}"], Ts, y, ls_)
        big = single(L[f"{a.big}__{cond}"], Tb, y, lb_)
        args = (L[f"{a.small}__{cond}"], L[f"{a.big}__{cond}"], Ts, Tb, tau1, a.tau2, y, ls_, lb_)
        casc = run_cascade(*args)
        flag = L[f"shift__{cond}"] > sh["thr"]
        c_esc = run_cascade(*args, flag=flag, policy="escalate")
        c_stop = run_cascade(*args, flag=flag, policy="stop")
        for r_, nm in ((casc, "cascade"), (c_esc, "cascade_shift_escalate"), (c_stop, "cascade_shift_stop")):
            r_["frac_flagged"] = float(flag.mean())
        small["frac_flagged"] = big["frac_flagged"] = float(flag.mean())
        for name, r in (("small_only", small), ("big_only", big), ("cascade", casc),
                        ("cascade_shift_escalate", c_esc), ("cascade_shift_stop", c_stop)):
            rows.append(dict(condition=cond, system=name, **{k: round(v, 4) for k, v in r.items()}))
        if cond == "clean":
            summary = dict(tau1=tau1, tau2=a.tau2, small=a.small, big=a.big, lat_small_ms=ls_, lat_big_ms=lb_,
                           compute_saved_vs_big_pct=round(100 * (1 - casc["avg_latency_ms"] / lb_), 1),
                           small_only=small, big_only=big, cascade=casc)
    with open(R / "cascade_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (R / "cascade.json").write_text(json.dumps(summary, indent=1))

    # Plot 1: trade-off curve on clean test set
    curve = sweep("clean", yt)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot([r["avg_latency_ms"] for r in curve], [100 * r["false_go"] for r in curve], "-", color="tab:purple", label="cascade (sweep of tau1)")
    s0, b0, c0 = summary["small_only"], summary["big_only"], summary["cascade"]
    ax.scatter(s0["avg_latency_ms"], 100 * s0["false_go"], c="tab:green", s=70, label="small only", zorder=3)
    ax.scatter(b0["avg_latency_ms"], 100 * b0["false_go"], c="tab:red", s=70, label="big only", zorder=3)
    ax.scatter(c0["avg_latency_ms"], 100 * c0["false_go"], marker="*", c="gold", edgecolors="k", s=200, label="chosen operating point", zorder=4)
    ax.set_xlabel("average latency per frame (ms, 1 CPU thread)"); ax.set_ylabel("false-go rate (%)  [lower = safer]")
    ax.set_title("Safety vs compute trade-off (test set)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(R / "tradeoff.png", dpi=130); plt.close(fig)

    # Plot 2: robustness under corruption (safety AND availability cost side by side)
    conds = ["clean"] + CORRUPTIONS
    systems = (("small_only", "tab:green"), ("big_only", "tab:red"), ("cascade", "tab:purple"),
               ("cascade_shift_escalate", "tab:orange"), ("cascade_shift_stop", "tab:blue"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, key, title in ((axes[0], "false_go", "Dangerous errors: false-go rate (%)  [lower = safer]"),
                           (axes[1], "false_stop", "Availability cost: false-stop rate (%)  [lower = fewer needless stops]")):
        for i, (sysname, col) in enumerate(systems):
            vals = [100 * next(r[key] for r in rows if r["condition"] == c and r["system"] == sysname) for c in conds]
            ax.bar(np.arange(len(conds)) + (i - 2) * 0.16, vals, 0.16, label=sysname, color=col)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds); ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(R / "robustness.png", dpi=130); plt.close(fig)
    print(f"[cascade] clean test: small {s0['false_go']:.3f} | big {b0['false_go']:.3f} | cascade {c0['false_go']:.3f} false-go; "
          f"compute saved vs big-only: {summary['compute_saved_vs_big_pct']}%")


if __name__ == "__main__":
    main()
