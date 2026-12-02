"""One command runs the whole pipeline.
    python run_all.py --smoke                       # synthetic data, ~minutes, checks everything works
    python run_all.py --data data/nyu_crops.npz --pretrained --epochs-tiny 30 --epochs-big 6 --kd
"""
import argparse, subprocess, sys


def sh(mod, *args):
    cmd = [sys.executable, "-m", f"safeedge.{mod}", *map(str, args)]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nyu_crops.npz")
    ap.add_argument("--smoke", action="store_true", help="use synthetic data (NOT for reported results)")
    ap.add_argument("--epochs-tiny", type=int, default=30)
    ap.add_argument("--epochs-big", type=int, default=6)
    ap.add_argument("--big", default="resnet18", choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--margin", type=float, default=0.0, help="drop ambiguous TRAIN crops within this many metres of the label threshold")
    ap.add_argument("--kd", action="store_true", help="also train a distilled tiny model (tiny_kd)")
    a = ap.parse_args()

    data = a.data
    if a.smoke:
        from safeedge.data import make_synthetic
        data = make_synthetic("data/synthetic.npz")
        a.epochs_tiny, a.epochs_big = min(a.epochs_tiny, 12), min(a.epochs_big, 2)

    tr = ["--data", data, "--margin", a.margin]
    sh("train", *tr, "--model", "tiny", "--epochs", a.epochs_tiny)
    sh("train", *tr, "--model", a.big, "--epochs", a.epochs_big, "--lr", 5e-4, *(["--pretrained"] if a.pretrained else []))
    small = "tiny"
    if a.kd:
        sh("train", *tr, "--model", "tiny", "--name", "tiny_kd", "--epochs", a.epochs_tiny, "--teacher", f"models/{a.big}.pt")
        small = "tiny_kd"
    sh("export", "--data", data)
    sh("benchmark")
    sh("evaluate", "--data", data)
    sh("cascade", "--small", f"{small}_int8", "--big", f"{a.big}_int8")
    sh("report")
    print("\nDone. See results/RESULTS.md and results/*.png")


if __name__ == "__main__":
    main()
