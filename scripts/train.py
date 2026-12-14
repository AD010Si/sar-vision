"""Fine-tune YOLO11 on SSDD, with axis-aligned (det) or oriented (obb) boxes.

    python scripts/train.py --task obb --data data/ssdd/obb/data.yaml --epochs 100 --device 0
    python scripts/train.py --task det --smoke        # 1-epoch CPU check on 16 images
"""
import argparse
import os
import shutil
import tempfile


def smoke_subset(data_yaml):
    """A 16-image copy of the dataset, for a quick CPU run."""
    root = os.path.dirname(os.path.abspath(data_yaml))
    tmp = tempfile.mkdtemp(prefix="ssdd_smoke_")
    for split in ("train", "val"):
        names = sorted(os.listdir(os.path.join(root, "images", split)))[:16]
        for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
            os.makedirs(os.path.join(tmp, sub, split), exist_ok=True)
            for n in names:
                shutil.copy(os.path.join(root, sub, split, os.path.splitext(n)[0] + ext), os.path.join(tmp, sub, split))
    y = os.path.join(tmp, "data.yaml")
    with open(y, "w") as f:
        f.write(f"path: {tmp}\ntrain: images/train\nval: images/val\nnames:\n  0: ship\n")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["det", "obb"], default="det")
    ap.add_argument("--data")
    ap.add_argument("--model", help="default: yolo11s.pt or yolo11s-obb.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name")
    ap.add_argument("--degrees", type=float, default=0.0, help="rotation augmentation; same for det and obb so the comparison changes only the box type")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    data = args.data or f"data/ssdd/{args.task}/data.yaml"
    model = args.model or ("yolo11s-obb.pt" if args.task == "obb" else "yolo11s.pt")
    if args.smoke:
        data, model, args.epochs, args.imgsz, args.batch, args.device = smoke_subset(data), model.replace("11s", "11n"), 1, 320, 8, "cpu"
    name = args.name or f"{os.path.splitext(os.path.basename(model))[0]}_{os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(data))))}"

    YOLO(model).train(
        data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
        seed=0, deterministic=True, patience=30, project=os.path.abspath("runs"), name=name, exist_ok=True,
        workers=2 if args.smoke else 8, plots=True,
        # SAR chips are grey and seen from straight above: no colour jitter, vertical flips are as valid as horizontal
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.2, flipud=0.5, fliplr=0.5, degrees=args.degrees,
    )


if __name__ == "__main__":
    main()
