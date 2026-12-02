"""Assemble results/RESULTS.md from the CSV/JSON outputs (paste into your report)."""
import csv, json
from pathlib import Path


def table(rows, cols, fmt=None):
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join((fmt.get(c, "{}")).format(float(r[c])) if c in fmt else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def main(results="results"):
    R = Path(results)
    bench, var, casc = read(R / "benchmark.csv"), read(R / "variants.csv"), read(R / "cascade_table.csv")
    cj = json.loads((R / "cascade.json").read_text())
    md = ["# SafeEdge-Nav results (auto-generated)\n",
          "## 1. Edge benchmark (batch 1, single CPU thread)\n",
          table(bench, ["model", "params", "macs_M", "size_kb", "lat_mean_ms", "lat_p95_ms", "fps", "peak_ram_mb"]),
          "\n## 2. Quantisation: accuracy, safety and calibration (clean test set)\n",
          table(var, ["model", "variant", "acc", "false_go", "false_stop", "ece_raw", "ece_cal", "temperature"],
                {"acc": "{:.3f}", "false_go": "{:.3f}", "false_stop": "{:.3f}", "ece_raw": "{:.3f}", "ece_cal": "{:.3f}", "temperature": "{:.2f}"}),
          "\n" + "\n".join(f"![reliability {p.stem[12:]}]({p.name})" for p in sorted(R.glob("reliability_*.png"))) + "\n",
          "\n## 3. Cascade vs single models\n",
          f"Operating point (chosen on validation): tau1={cj['tau1']:.2f}, tau2={cj['tau2']}. "
          f"Compute saved vs always running the big model: **{cj['compute_saved_vs_big_pct']}%**.\n",
          table([r for r in casc if r["condition"] == "clean"],
                ["system", "false_go", "false_stop", "frac_escalated", "frac_safe_stop", "avg_latency_ms"]),
          "\n![tradeoff](tradeoff.png)\n",
          "\n## 4. Robustness under distribution shift (severity 2)\n",
          table(casc, ["condition", "system", "false_go", "false_stop", "frac_safe_stop", "frac_flagged", "avg_latency_ms"]),
          "\n![robustness](robustness.png)\n"]
    (R / "RESULTS.md").write_text("\n".join(md))
    print(f"[report] wrote {R/'RESULTS.md'}")


if __name__ == "__main__":
    main()
