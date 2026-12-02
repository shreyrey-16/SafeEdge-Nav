"""Edge-style benchmark: batch-1 latency on a SINGLE CPU thread, model size, peak RAM, params, MACs.
Each model is benchmarked in its own subprocess so peak-RAM numbers do not contaminate each other."""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path
import numpy as np
from .infer import session
from .data import IMG


def bench_one(path, threads=1, warm=30, iters=300):
    import psutil
    sess = session(path, threads)
    x = np.random.rand(1, 3, IMG, IMG).astype(np.float32)
    for _ in range(warm):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(iters):
        t = time.perf_counter(); sess.run(None, {"input": x}); ts.append((time.perf_counter() - t) * 1e3)
    ts = np.array(ts)
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", mi.rss)
    return dict(model=Path(path).stem, size_kb=round(Path(path).stat().st_size / 1024, 1),
                lat_mean_ms=round(float(ts.mean()), 3), lat_p50_ms=round(float(np.median(ts)), 3),
                lat_p95_ms=round(float(np.percentile(ts, 95)), 3), fps=round(1000 / float(ts.mean()), 1),
                peak_ram_mb=round(peak / 2 ** 20, 1), threads=threads)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", default="models/onnx")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results/benchmark.csv")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--one", default=None)
    a = ap.parse_args(argv)
    if a.one:
        print("BENCH_JSON " + json.dumps(bench_one(a.one, a.threads)))
        return
    from .models import load_model, count_params, count_macs
    rows = []
    for p in sorted(Path(a.onnx_dir).glob("*.onnx")):
        r = subprocess.run([sys.executable, "-m", "safeedge.benchmark", "--one", str(p), "--threads", str(a.threads)],
                           capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith("BENCH_JSON ")]
        if not line:
            print("benchmark failed for", p, r.stderr[-500:]); continue
        row = json.loads(line[0][len("BENCH_JSON "):])
        base = p.stem.rsplit("_", 1)[0]
        m, _ = load_model(Path(a.models) / f"{base}.pt")
        row["params"], row["macs_M"] = count_params(m), round(count_macs(m) / 1e6, 2)
        rows.append(row)
        print(f"[bench] {row['model']:<22} {row['lat_mean_ms']:>8.3f} ms  {row['fps']:>8.1f} FPS  {row['size_kb']:>9.1f} KB  {row['peak_ram_mb']:>7.1f} MB RAM")
    Path(a.out).parent.mkdir(exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
