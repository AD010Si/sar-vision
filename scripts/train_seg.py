"""Train a building-segmentation U-Net on SpaceNet 6 arrays from scripts/prepare_sn6.py.

    python scripts/train_seg.py --data /tmp/sn6 --modality sar
    python scripts/train_seg.py --data /tmp/sn6 --modality sar --init-from runs/seg_rgb/best.pt --name seg_sar_from_rgb
    python scripts/train_seg.py --data data/sn6_sample --modality fusion --smoke

Every model: U-Net, ResNet-34 encoder (ImageNet weights), 2 outputs (building, wall between
touching buildings), the same schedule and augmentation (random 448 px crops; no flips or
rotations, because they would change the radar look direction). The checkpoint and the
post-processing thresholds are chosen on val by building F1; test is scored once at the end.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sarvision.buildings import f1, match_counts  # noqa: E402
from sarvision.seg import (MODALITIES, build_model, channel_stats, gt_instances,  # noqa: E402
                           load_except_first_conv, min_area_px, postprocess, stack, targets, valid_mask)


class Tiles(torch.utils.data.Dataset):
    def __init__(self, arrays, modality, idx, mean, std, crop=None):
        self.a, self.m, self.idx, self.crop = arrays, modality, idx, crop
        self.mean, self.std = mean[:, None, None], std[:, None, None]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        x = stack(self.a, self.m, i).astype(np.float32)
        valid = valid_mask(self.a, i)
        x = np.where(valid, (x - self.mean) / self.std, 0).astype(np.float32)
        y = targets(np.asarray(self.a["inst"][i]))
        if self.crop:
            S = x.shape[-1]
            r, c = np.random.randint(0, S - self.crop + 1, 2)
            sl = (slice(r, r + self.crop), slice(c, c + self.crop))
            x, y, valid = x[(slice(None),) + sl], y[(slice(None),) + sl], valid[sl]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(valid.copy())


def loss_fn(logits, y, valid):
    w = valid[:, None].float()
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    bce = (bce * w).sum() / w.sum().clamp(min=1) / 2
    p = torch.sigmoid(logits[:, 0]) * valid
    t = y[:, 0] * valid
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return bce + dice


@torch.no_grad()
def predict(model, ds, device, bs=8):
    model.eval()
    out = []
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=2)
    for x, _, _ in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            p = torch.sigmoid(model(x.to(device)).float())
        out.append((p.cpu().numpy() * 255).astype(np.uint8))
    return np.concatenate(out)


def score(probs, arrays, idx, min_area, **th):
    """Building F1 over tiles; also per-tile counts for bootstrapping."""
    rows, T = [], [0, 0, 0]
    for p, i in zip(probs, idx):
        valid = valid_mask(arrays, i)
        pred = postprocess(p[0] / 255.0, p[1] / 255.0, valid, min_area=min_area, **th)
        gt = gt_instances(np.asarray(arrays["inst"][i]), valid, min_area)
        tp, n_p, n_g = match_counts(pred, gt)
        T = [T[0] + tp, T[1] + n_p, T[2] + n_g]
        inter = ((p[0] > 127) & (gt > 0) & valid).sum()
        union = (((p[0] > 127) | (gt > 0)) & valid).sum()
        rows.append(dict(idx=int(i), tp=tp, n_pred=n_p, n_gt=n_g, inter=int(inter), union=int(union)))
    out = f1(*T)
    out.update(tp=T[0], n_pred=T[1], n_gt=T[2],
               pixel_iou=sum(r["inter"] for r in rows) / max(sum(r["union"] for r in rows), 1))
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--modality", choices=list(MODALITIES), required=True)
    ap.add_argument("--name")
    ap.add_argument("--init-from", help="checkpoint of a model trained on another modality")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--crop", type=int, default=448)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run to check the pipeline")
    args = ap.parse_args()
    name = args.name or f"seg_{args.modality}"
    out = os.path.join("runs", name)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)

    arrays = {k: np.load(os.path.join(args.data, k + ".npy"), mmap_mode="r") for k in ("sar", "rgb", "inst")}
    meta = pd.read_csv(os.path.join(args.data, "meta.csv"))
    split = {s: meta.idx[meta.split == s].to_numpy() for s in ("train", "val", "test")}
    empty = [s for s, v in split.items() if len(v) == 0]
    if empty and not args.smoke:
        sys.exit(f"empty split(s) {empty} in meta.csv; run scripts/split_sn6.py --data {args.data}")
    if args.smoke:
        split = {s: meta.idx.to_numpy()[:4] for s in split}
        args.epochs, args.crop, args.batch = 1, 256, 2
    S = arrays["sar"].shape[-1]
    min_area = min_area_px(S)
    mean, std = channel_stats(arrays, args.modality, split["train"])
    device = torch.device(args.device)

    model = build_model(mean.size, pretrained=not args.smoke).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu")
        n, tot = load_except_first_conv(model, {k: v.float() for k, v in ck["model"].items()})
        print(f"initialised {n}/{tot} tensors from {args.init_from}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_dl = torch.utils.data.DataLoader(Tiles(arrays, args.modality, split["train"], mean, std, args.crop),
                                           batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                           drop_last=True, persistent_workers=args.workers > 0)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    val_ds = Tiles(arrays, args.modality, split["val"], mean, std)

    best, hist = -1, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, y, v in train_dl:
            x, y, v = x.to(device), y.to(device), v.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
            loss = loss_fn(logits.float(), y, v)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        m, _ = score(predict(model, val_ds, device), arrays, split["val"], min_area)
        hist.append(dict(epoch=ep, loss=tot / len(train_dl), **{k: m[k] for k in ("f1", "precision", "recall", "pixel_iou")}))
        print(f"ep {ep:3d} loss {hist[-1]['loss']:.4f} val F1 {m['f1']:.4f} P {m['precision']:.3f} "
              f"R {m['recall']:.3f} IoU {m['pixel_iou']:.3f} {time.time() - t0:.0f}s", flush=True)
        if m["f1"] > best:
            best = m["f1"]
            torch.save(dict(model={k: v.half() for k, v in model.state_dict().items()}, mean=mean.tolist(), std=std.tolist(),
                            modality=args.modality, size=S, epoch=ep), os.path.join(out, "best.pt"))
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)

    # thresholds chosen on val, then test scored once
    ck = torch.load(os.path.join(out, "best.pt"), map_location="cpu")
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    pv = predict(model, val_ds, device)
    grid = [dict(t_mask=a, t_seed=b, t_border=c) for a in (0.4, 0.5) for b in (0.5, 0.6, 0.7) for c in (0.3, 0.5)]
    tuned = max(grid, key=lambda th: score(pv, arrays, split["val"], min_area, **th)[0]["f1"])
    val_m, _ = score(pv, arrays, split["val"], min_area, **tuned)
    pt = predict(model, Tiles(arrays, args.modality, split["test"], mean, std), device)
    test_m, rows = score(pt, arrays, split["test"], min_area, **tuned)
    with open(os.path.join(out, "test_tiles.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    keep = split["test"][np.linspace(0, len(split["test"]) - 1, min(24, len(split["test"]))).astype(int)]
    pos = {int(i): k for k, i in enumerate(split["test"])}
    np.savez_compressed(os.path.join(out, "test_examples.npz"), idx=keep, prob=pt[[pos[int(i)] for i in keep]])
    res = dict(name=name, modality=args.modality, init_from=args.init_from, best_epoch=int(ck["epoch"]),
               thresholds=tuned, val=val_m, test=test_m, minutes=(time.time() - t0) / 60,
               tiles={s: int(len(v)) for s, v in split.items()}, min_area_px=min_area)
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)
    print(f"TEST {name}: F1 {test_m['f1']:.4f} P {test_m['precision']:.3f} R {test_m['recall']:.3f} "
          f"pixel IoU {test_m['pixel_iou']:.3f} (thresholds {tuned}, best epoch {ck['epoch']})", flush=True)


if __name__ == "__main__":
    main()
