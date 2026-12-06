"""Arabic Handwritten Characters Dataset (Kaggle: mloey1/ahcd1) - CNN classifier.

Runs on CPU (local) or GPU (Colab) with the same code.
Data: csvTrainImages 13440x1024 (32x32), csvTrainLabel 13440x1,
      csvTestImages 3360x1024, csvTestLabel 3360x1. Labels 1..28.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import torchvision.transforms as T


def find_data(root):
    """Locate the four CSVs wherever the dataset was unpacked."""
    names = {
        "xtr": "csvTrainImages 13440x1024.csv",
        "ytr": "csvTrainLabel 13440x1.csv",
        "xte": "csvTestImages 3360x1024.csv",
        "yte": "csvTestLabel 3360x1.csv",
    }
    found = {}
    for k, n in names.items():
        hit = None
        for dirpath, _, files in os.walk(root):
            if n in files:
                hit = os.path.join(dirpath, n)
                break
        if hit is None:
            raise FileNotFoundError(n)
        found[k] = hit
    return found


def load_split(xp, yp):
    X = np.loadtxt(xp, delimiter=",", dtype=np.uint8).reshape(-1, 32, 32)
    y = np.loadtxt(yp, delimiter=",", dtype=np.int64).ravel()
    return X, y


class Net(nn.Module):
    """Small VGG-style CNN: 3 conv blocks + global average pool."""
    def __init__(self, nclass=28, width=32):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(block(1, width), block(width, width * 2), block(width * 2, width * 4))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width * 4, nclass))

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--out", default="ahcd_run")
    ap.add_argument("--bench", action="store_true", help="time a few batches then exit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} device={dev} threads={torch.get_num_threads()}", flush=True)

    paths = find_data(args.root)
    Xtr, ytr = load_split(paths["xtr"], paths["ytr"])
    Xte, yte = load_split(paths["xte"], paths["yte"])
    print(f"train {Xtr.shape} labels[{ytr.min()}..{ytr.max()}] classes={len(np.unique(ytr))}", flush=True)
    print(f"test  {Xte.shape} labels[{yte.min()}..{yte.max()}] classes={len(np.unique(yte))}", flush=True)
    print(f"pixel range train {Xtr.min()}..{Xtr.max()}  test {Xte.min()}..{Xte.max()}", flush=True)
    tr_counts = np.bincount(ytr, minlength=29)[1:]
    te_counts = np.bincount(yte, minlength=29)[1:]
    print(f"per-class train min/max {tr_counts.min()}/{tr_counts.max()}  test min/max {te_counts.min()}/{te_counts.max()}", flush=True)

    # float tensors, /255, add channel dim
    Xtr_t = torch.from_numpy(Xtr).float().div_(255.0).unsqueeze(1)
    Xte_t = torch.from_numpy(Xte).float().div_(255.0).unsqueeze(1)
    ytr_t = torch.from_numpy(ytr - 1)
    yte_t = torch.from_numpy(yte - 1)

    tf_train = T.Compose([
        T.RandomAffine(degrees=8, translate=(0.07, 0.07), scale=(0.9, 1.1), shear=4, fill=0),
    ])
    tf_eval = T.Compose([])

    ds_tr = TensorDataset(Xtr_t, ytr_t)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    dl_te = DataLoader(TensorDataset(Xte_t, yte_t), batch_size=512, shuffle=False, num_workers=0)

    model = Net(width=args.width).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params {nparam/1e3:.1f}k", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.25)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    @torch.no_grad()
    def evaluate(loader, tf):
        model.eval(); correct = 0; tot = 0; losses = 0.0
        preds_all, ys_all = [], []
        for xb, yb in loader:
            xb = tf(xb).to(dev)
            logits = model(xb)
            losses += F.cross_entropy(logits, yb.to(dev), reduction="sum").item()
            p = logits.argmax(1).cpu()
            correct += (p == yb).sum().item(); tot += yb.numel()
            preds_all.append(p); ys_all.append(yb)
        return correct / tot, losses / tot, torch.cat(preds_all).numpy(), torch.cat(ys_all).numpy()

    if args.bench:
        model.train(); t0 = time.time(); nb = 0
        for xb, yb in dl_tr:
            xb = tf_train(xb).to(dev)
            loss = crit(model(xb), yb.to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            nb += 1
            if nb == 20: break
        dt = (time.time() - t0) / nb
        print(f"bench: {dt*1000:.0f} ms/batch of {args.batch} -> ~{dt*len(dl_tr)/60:.1f} min/epoch", flush=True)
        return

    os.makedirs(args.out, exist_ok=True)
    best = -1.0; best_epoch = -1; hist = []; start = 1
    lp = os.path.join(args.out, "last.pt")
    if os.path.exists(lp):
        c = torch.load(lp, map_location=dev)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        best, best_epoch, hist, start = c["best"], c["best_epoch"], c["hist"], c["ep"] + 1
        print("resumed from epoch", c["ep"], flush=True)
    for ep in range(start, args.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0; nb = 0
        for xb, yb in dl_tr:
            xb = tf_train(xb).to(dev); yb = yb.to(dev)
            loss = crit(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            run += loss.item(); nb += 1
        acc, te_loss, _, _ = evaluate(dl_te, tf_eval)
        hist.append({"epoch": ep, "train_loss": run / nb, "test_loss": te_loss, "test_acc": acc, "sec": time.time() - t0})
        flag = ""
        if acc > best:
            best, best_epoch = acc, ep
            torch.save({"model": model.state_dict(), "acc": acc, "epoch": ep, "width": args.width}, os.path.join(args.out, "best.pt"))
            flag = " *best"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best, "best_epoch": best_epoch, "hist": hist, "ep": ep}, lp)
        print(f"ep {ep:02d} train_loss {run/nb:.4f} test_acc {acc:.4f} ({time.time()-t0:.0f}s){flag}", flush=True)

    ck = torch.load(os.path.join(args.out, "best.pt"), map_location=dev)
    model.load_state_dict(ck["model"])
    acc, te_loss, pred, ys = evaluate(dl_te, tf_eval)

    ncls = 28
    cm = np.zeros((ncls, ncls), dtype=int)
    for t, p in zip(ys, pred):
        cm[t, p] += 1
    per_class = cm.diagonal() / cm.sum(1)
    macro_f1 = 0.0
    for c in range(ncls):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        macro_f1 += (2 * prec * rec / (prec + rec)) if prec + rec else 0.0
    macro_f1 /= ncls

    pairs = []
    for i in range(ncls):
        for j in range(ncls):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), i + 1, j + 1))
    pairs.sort(reverse=True)

    summary = {
        "device": dev,
        "train_images": int(len(Xtr)), "test_images": int(len(Xte)),
        "classes": ncls, "params": int(nparam), "epochs": args.epochs,
        "best_epoch": best_epoch, "test_acc": float(acc), "macro_f1": float(macro_f1),
        "per_class_acc": [round(float(x), 4) for x in per_class],
        "weakest_classes": sorted([(round(float(per_class[i]), 4), i + 1) for i in range(ncls)])[:5],
        "top_confusions": [{"true": t, "pred": p, "n": n} for n, t, p in pairs[:12]],
        "history": hist,
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("FINAL test_acc %.4f macro_f1 %.4f best_epoch %d" % (acc, macro_f1, best_epoch), flush=True)
    print("weakest classes (acc, label):", summary["weakest_classes"], flush=True)
    print("top confusions true->pred:", [(t, p, n) for n, t, p in pairs[:10]], flush=True)
    print("saved:", os.path.abspath(os.path.join(args.out, "best.pt")), flush=True)


if __name__ == "__main__":
    main()
