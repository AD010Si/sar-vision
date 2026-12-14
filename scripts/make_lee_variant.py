"""Copy the converted SSDD dataset with Lee-filtered images (labels are reused).

    python scripts/make_lee_variant.py --src data/ssdd --dst data/ssdd_lee --size 7
"""
import argparse
import glob
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sarvision.speckle import lee_filter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/ssdd")
    ap.add_argument("--dst", default="data/ssdd_lee")
    ap.add_argument("--size", type=int, default=7)
    args = ap.parse_args()
    done = {}
    for kind in ("det", "obb"):
        for split in ("train", "val", "test"):
            out_dir = os.path.join(args.dst, kind, "images", split)
            os.makedirs(out_dir, exist_ok=True)
            lab_dst = os.path.join(args.dst, kind, "labels", split)
            os.makedirs(os.path.dirname(lab_dst), exist_ok=True)
            if not os.path.lexists(lab_dst):
                os.symlink(os.path.abspath(os.path.join(args.src, kind, "labels", split)), lab_dst)
            for p in sorted(glob.glob(os.path.join(args.src, kind, "images", split, "*.jpg"))):
                name = os.path.basename(p)
                dst = os.path.join(out_dir, name)
                if name in done:  # det and obb share images: filter once, link the second
                    if not os.path.lexists(dst):
                        os.symlink(os.path.abspath(done[name]), dst)
                    continue
                img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                cv2.imwrite(dst, cv2.cvtColor(lee_filter(img, args.size), cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                done[name] = dst
        for sub in ("test_inshore", "test_offshore"):
            with open(os.path.join(args.src, kind, sub + ".txt")) as f:
                names = [os.path.basename(line.strip()) for line in f if line.strip()]
            with open(os.path.join(args.dst, kind, sub + ".txt"), "w") as f:
                f.write("\n".join(os.path.abspath(os.path.join(args.dst, kind, "images", "test", n)) for n in names) + "\n")
        with open(os.path.join(args.dst, kind, "data.yaml"), "w") as f:
            f.write(f"path: {os.path.abspath(os.path.join(args.dst, kind))}\ntrain: images/train\nval: images/val\n"
                    f"test: images/test\nnames:\n  0: ship\n")
    print(f"wrote {len(done)} Lee-filtered images ({args.size}x{args.size}) to {args.dst}")


if __name__ == "__main__":
    main()
