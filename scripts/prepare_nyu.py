"""Build the go/stop dataset from NYU Depth V2 (labeled subset, 1449 RGB-D indoor images).

Labels are DERIVED FROM DEPTH: for each random crop we look at the lower-central 'driving corridor' of the depth map.
If the 10th-percentile depth there is closer than --thr metres, the scene is BLOCKED (stop), else FREE (go).
The classifier only ever sees RGB, so it must learn to reproduce a depth-based safety rule from a single camera.

Splits are made by contiguous image blocks (not by crops) so near-duplicate frames from the same scene never leak
between train / val / test.

Usage:
    python scripts/prepare_nyu.py --download            # fetch the 2.8 GB official .mat (once)
    python scripts/prepare_nyu.py --mat data/nyu_depth_v2_labeled.mat --out data/nyu_crops.npz
"""
import argparse, sys, urllib.request
from pathlib import Path
import numpy as np
import cv2
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safeedge.data import IMG

URL = "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"


def download(dst):
    dst = Path(dst); dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        print("already downloaded:", dst); return
    def hook(b, bs, total):
        print(f"\r  {b*bs/1e6:7.0f} / {total/1e6:.0f} MB", end="", flush=True)
    print("downloading", URL); urllib.request.urlretrieve(URL, dst, hook); print("\nsaved", dst)


def label_crop(depth, thr, pct=10):
    h, w = depth.shape
    roi = depth[int(.50 * h):int(.95 * h), int(.30 * w):int(.70 * w)]
    roi = roi[roi > 0]                          # 0 = missing depth
    if roi.size < 50:
        return None
    v = float(np.percentile(roi, pct))
    return int(v < thr), v                       # (1 = BLOCKED, corridor depth in metres)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--mat", default="data/nyu_depth_v2_labeled.mat")
    ap.add_argument("--out", default="data/nyu_crops.npz")
    ap.add_argument("--thr", type=float, default=1.0, help="blocked if closer than this many metres")
    ap.add_argument("--crops", type=int, default=8, help="random crops per image (image itself is always included)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.download:
        download(a.mat)
    rng = np.random.default_rng(a.seed)
    f = h5py.File(a.mat, "r")
    imgs, deps = f["images"], f["depths"]       # (N,3,W,H) and (N,W,H)
    n = imgs.shape[0]
    block = 20
    split_of = lambda i: ("test" if (i // block) % 10 in (0, 1) else "val" if (i // block) % 10 == 2 else "train")
    out = {f"{k}_{s}": [] for s in ("train", "val", "test") for k in ("x", "y", "d")}
    for i in range(n):
        rgb = np.asarray(imgs[i]).transpose(2, 1, 0)          # -> (H=480, W=640, 3)
        dep = np.asarray(deps[i]).T.astype(np.float32)        # -> (480, 640) metres
        H, W = dep.shape
        views = [(0, 0, W, H)]
        for _ in range(a.crops):
            s = rng.uniform(0.6, 1.0); cw, ch = int(W * s), int(H * s)
            x0, y0 = rng.integers(0, W - cw + 1), rng.integers(0, H - ch + 1)
            views.append((x0, y0, cw, ch))
        for (x0, y0, cw, ch) in views:
            r = label_crop(dep[y0:y0 + ch, x0:x0 + cw], a.thr)
            if r is None: continue
            y, dv = r
            im = cv2.resize(rgb[y0:y0 + ch, x0:x0 + cw], (IMG, IMG), interpolation=cv2.INTER_AREA)
            sp = split_of(i); out[f"x_{sp}"].append(im); out[f"y_{sp}"].append(y); out[f"d_{sp}"].append(dv)
        if i % 100 == 0: print(f"  processed {i}/{n}", flush=True)
    empty = [k for k, v in out.items() if not v]
    if empty:
        sys.exit(f"empty splits {empty}: need at least ~60 images (the real NYU file has 1449)")
    res = {k: (np.stack(v).astype(np.uint8) if k.startswith("x") else
               np.array(v, dtype=np.float32 if k.startswith("d") else np.int64)) for k, v in out.items()}
    res["thr"] = np.float32(a.thr)
    np.savez_compressed(a.out, **res)
    for s in ("train", "val", "test"):
        y = res[f"y_{s}"]; print(f"{s:>5}: {len(y):6d} samples | blocked {100*y.mean():.1f}%")
    print("saved", a.out, "\nTIP: if the blocked share is far from ~30-60%, adjust --thr and re-run.")


if __name__ == "__main__":
    main()
