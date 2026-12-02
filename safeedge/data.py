"""Data utilities: dataset loading, synthetic smoke-test data, corruptions.

Class convention everywhere in this repo:
    0 = FREE    (safe to go)
    1 = BLOCKED (must stop)
"False-go" = a BLOCKED scene predicted FREE. This is the dangerous error.
"""
import numpy as np
import cv2

IMG = 96
FREE, BLOCKED = 0, 1
CLASS_NAMES = ["FREE (go)", "BLOCKED (stop)"]
CORRUPTIONS = ["noise", "blur", "dark", "fog"]


def load_npz(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def to_nchw(x_uint8):
    """(N,H,W,3) uint8 -> (N,3,H,W) float32 in [0,1]."""
    return np.ascontiguousarray((x_uint8.astype(np.float32) / 255.0).transpose(0, 3, 1, 2))


def prep_frame(frame_rgb):
    """Single RGB frame (any size) -> (1,3,IMG,IMG) float32, same preprocessing as training."""
    im = cv2.resize(frame_rgb, (IMG, IMG), interpolation=cv2.INTER_AREA)
    return to_nchw(im[None])


def shift_features(x_uint8):
    """Cheap per-image statistics used as a distribution-shift detector:
    brightness, contrast, log Laplacian variance (sharpness/noise), mean |Laplacian|. ~0.05 ms per frame."""
    g = x_uint8.astype(np.float32).mean(axis=3) / 255.0
    f = np.empty((len(g), 4), np.float32)
    for i, im in enumerate(g):
        lap = cv2.Laplacian(im, cv2.CV_32F)
        f[i] = [im.mean(), im.std(), np.log(lap.var() + 1e-6), np.abs(lap).mean()]
    return f


def shift_score(feats, mean, std):
    """Root-mean-square z-score of the statistics w.r.t. the training distribution."""
    return np.sqrt((((feats - mean) / std) ** 2).mean(axis=1))


def corrupt(x, kind, severity=2, seed=0):
    """Apply a covariate-shift corruption to a uint8 batch (N,H,W,3)."""
    if kind == "clean":
        return x
    rng = np.random.default_rng(seed + severity)
    s = severity - 1
    xf = x.astype(np.float32) / 255.0
    if kind == "noise":
        out = xf + rng.normal(0, [0.05, 0.10, 0.20][s], xf.shape).astype(np.float32)
    elif kind == "blur":
        sig = [1.0, 2.0, 3.0][s]
        out = np.stack([cv2.GaussianBlur(im, (0, 0), sig) for im in xf])
    elif kind == "dark":
        out = xf * [0.6, 0.4, 0.2][s]
    elif kind == "fog":
        a = [0.3, 0.5, 0.7][s]
        out = xf * (1 - a) + a * 0.85
    else:
        raise ValueError(kind)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------
# Synthetic data: ONLY for smoke-testing the pipeline (no download needed).
# --------------------------------------------------------------------------
def _synthetic_image(rng, blocked):
    base = rng.uniform(0.2, 0.8, 3)
    yy, xx = np.mgrid[0:IMG, 0:IMG] / IMG
    grad = (0.15 * rng.uniform(-1, 1) * yy + 0.15 * rng.uniform(-1, 1) * xx)[..., None]
    img = np.clip(base + grad + rng.normal(0, 0.03, (IMG, IMG, 3)), 0, 1).astype(np.float32)

    def box(x0, y0, x1, y1, contrast):
        col = np.clip(base + rng.choice([-1, 1]) * contrast * rng.uniform(0.7, 1.3, 3), 0, 1)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), [float(c) for c in col], -1)

    if blocked:
        w = rng.uniform(0.3, 0.6) * IMG
        cx = rng.uniform(0.4, 0.6) * IMG
        y0 = rng.uniform(0.45, 0.7) * IMG
        box(cx - w / 2, y0, cx + w / 2, IMG - 1, rng.uniform(0.12, 0.5))
    else:
        kind = rng.integers(0, 4)
        if kind == 0:    # object at the side
            cx = rng.choice([rng.uniform(0.0, 0.2), rng.uniform(0.8, 1.0)]) * IMG
            box(cx - 10, rng.uniform(0.3, 0.7) * IMG, cx + 10, IMG - 1, rng.uniform(0.15, 0.5))
        elif kind == 1:  # small object ahead
            cx = rng.uniform(0.4, 0.6) * IMG
            box(cx - 5, rng.uniform(0.6, 0.8) * IMG, cx + 5, rng.uniform(0.85, 0.95) * IMG, rng.uniform(0.15, 0.5))
        elif kind == 2:  # object high up (far away)
            cx = rng.uniform(0.2, 0.8) * IMG
            box(cx - 15, 2, cx + 15, rng.uniform(0.2, 0.35) * IMG, rng.uniform(0.15, 0.5))
        # kind == 3: empty floor
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def make_synthetic(path, n_train=1600, n_val=400, n_test=800, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        y = (rng.random(n) < 0.45).astype(np.int64)
        x = np.stack([_synthetic_image(rng, bool(b)) for b in y])
        out[f"x_{split}"], out[f"y_{split}"] = x, y
    np.savez_compressed(path, **out)
    print(f"[synthetic] wrote {path}  (SMOKE-TEST DATA, not for reported results)")
    return path
