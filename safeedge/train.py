"""Train a classifier (optionally with knowledge distillation from a teacher)."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .data import load_npz, to_nchw
from .models import build_model, load_model, count_params


def augment(x, strong=True):
    """x: float (B,3,H,W) in [0,1]. Flip + brightness/contrast jitter; 'strong' adds per-channel gain and a small
    random translation. Noise/blur/fog corruptions are NOT used here: they are held out for robustness testing."""
    B, _, H, W = x.shape
    flip = torch.rand(B) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    b = (torch.rand(B, 1, 1, 1) - 0.5) * (0.3 if strong else 0.2)
    c = 1 + (torch.rand(B, 1, 1, 1) - 0.5) * (0.4 if strong else 0.3)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * c + m + b
    if strong:
        x = x * (1 + (torch.rand(B, 3, 1, 1) - 0.5) * 0.2)
        pad = 4
        xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
        dx, dy = torch.randint(0, 2 * pad + 1, (B,)), torch.randint(0, 2 * pad + 1, (B,))
        x = torch.stack([xp[i, :, dy[i]:dy[i] + H, dx[i]:dx[i] + W] for i in range(B)])
    return x.clamp(0, 1)


@torch.no_grad()
def evaluate(model, x, y, bs=256):
    model.eval()
    logits = torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])
    pred = logits.argmax(1)
    loss = F.cross_entropy(logits, y).item()
    blocked = y == 1
    fgr = (pred[blocked] == 0).float().mean().item() if blocked.any() else 0.0
    fsr = (pred[~blocked] == 1).float().mean().item() if (~blocked).any() else 0.0
    bacc = 0.5 * ((1 - fgr) + (1 - fsr))     # balanced accuracy: 0.5 for a model that always says GO
    return loss, (pred == y).float().mean().item(), fgr, fsr, bacc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="tiny", choices=["tiny", "resnet18", "mobilenet_v3_small"])
    ap.add_argument("--name", default=None, help="checkpoint name (default: model)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--stop-weight", type=float, default=1.5,
                    help="CE weight on BLOCKED class; keep moderate to avoid excessive STOP predictions")
    ap.add_argument("--pretrained", action="store_true", help="ImageNet weights (needs internet once)")
    ap.add_argument("--teacher", default=None, help="teacher checkpoint for distillation")
    ap.add_argument("--kd-alpha", type=float, default=0.7)
    ap.add_argument("--kd-temp", type=float, default=4.0)
    ap.add_argument("--aug", default="strong", choices=["mild", "strong"])
    ap.add_argument("--select", default="balanced", choices=["balanced", "score", "loss"],
                    help="checkpoint selection: balanced accuracy (default), legacy safety score, or validation loss")
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--margin", type=float, default=0.0,
                    help="metres: drop TRAIN crops whose corridor depth is within this margin of the label threshold "
                         "(needs data made by the updated prepare_nyu.py). Val/test are never filtered.")
    ap.add_argument("--outdir", default="models")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    name = a.name or a.model
    d = load_npz(a.data)
    x_tr_np, y_tr_np = d["x_train"], d["y_train"]
    if a.margin > 0:
        if "d_train" in d:
            thr = float(d["thr"]); keep = np.abs(d["d_train"] - thr) > a.margin
            print(f"[train] margin {a.margin} m around thr {thr} m: keeping {keep.sum()}/{len(keep)} train crops "
                  f"({100*y_tr_np[keep].mean():.1f}% blocked)")
            x_tr_np, y_tr_np = x_tr_np[keep], y_tr_np[keep]
        else:
            print("[train] WARNING: --margin ignored, dataset has no depth values. Re-run scripts/prepare_nyu.py first.")
    xtr, ytr = torch.from_numpy(to_nchw(x_tr_np)), torch.from_numpy(y_tr_np).long()
    xva, yva = torch.from_numpy(to_nchw(d["x_val"])), torch.from_numpy(d["y_val"]).long()

    model = build_model(a.model, a.pretrained)
    teacher = load_model(a.teacher)[0] if a.teacher else None
    print(f"[train] {name}: {count_params(model):,} params | train={len(xtr)} val={len(xva)} | teacher={bool(teacher)}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * ((len(xtr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    cw = torch.tensor([1.0, a.stop_weight])

    best, log = None, []
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time()
        perm = torch.randperm(len(xtr)); run = 0.0
        for i in range(0, len(xtr), a.bs):
            idx = perm[i:i + a.bs]
            xb, yb = augment(xtr[idx], a.aug == "strong"), ytr[idx]
            out = model(xb)
            loss = F.cross_entropy(out, yb, weight=cw)
            if teacher is not None:
                with torch.no_grad():
                    tl = teacher(xb)
                kd = F.kl_div(F.log_softmax(out / a.kd_temp, 1), F.softmax(tl / a.kd_temp, 1),
                              reduction="batchmean") * a.kd_temp ** 2
                loss = (1 - a.kd_alpha) * loss + a.kd_alpha * kd
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            run += loss.item() * len(idx)
        vl, va, vf, vs, vb = evaluate(model, xva, yva)
        if a.select == "balanced":
            score = vb
        elif a.select == "score":
            score = vb - 0.25 * vf
        else:
            score = -vl
        log.append(dict(epoch=ep, train_loss=run / len(xtr), val_loss=vl, val_acc=va,
                        val_false_go=vf, val_false_stop=vs, val_bal_acc=vb))
        print(f"  ep {ep:02d}/{a.epochs} loss {run/len(xtr):.4f} | val loss {vl:.4f} "
              f"acc {va:.3f} bal-acc {vb:.3f} false-go {vf:.3f} false-stop {vs:.3f} "
              f"| {time.time()-t0:.1f}s")
        if best is None or score > best[3]:
            best = (vl, va, vf, score, ep, vs, vb)
            Path(a.outdir).mkdir(exist_ok=True)
            torch.save({"state": model.state_dict(), "model": a.model,
                        "val": dict(loss=vl, acc=va, false_go=vf, false_stop=vs, bal_acc=vb)},
                       f"{a.outdir}/{name}.pt")
            print(f"     -> new best checkpoint (epoch {ep})")
    Path(a.outdir, f"{name}_trainlog.json").write_text(json.dumps(log, indent=1))
    print(f"[train] saved {a.outdir}/{name}.pt (epoch {best[4]}: val loss {best[0]:.4f}, "
          f"acc {best[1]:.3f}, balanced acc {best[6]:.3f}, false-go {best[2]:.3f}, false-stop {best[5]:.3f})")


if __name__ == "__main__":
    main()
