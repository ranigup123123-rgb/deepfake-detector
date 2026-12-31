import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def stats_for(folder):
    files = sorted(f for f in Path(folder).rglob("*") if f.suffix.lower() in IMG_EXT)
    exts, widths, heights, sizes = Counter(), [], [], []
    for f in files:
        try:
            with Image.open(f) as im:
                w, h = im.size
        except Exception:
            continue
        exts[f.suffix.lower()] += 1
        widths.append(w)
        heights.append(h)
        sizes.append(f.stat().st_size / 1024)
    return exts, widths, heights, sizes


def main():
    ap = argparse.ArgumentParser(description="Compare real/ and fake/ for hidden differences")
    ap.add_argument("--root", required=True, help="folder that contains real/ and fake/")
    args = ap.parse_args()

    for name in ("real", "fake"):
        exts, w, h, s = stats_for(Path(args.root) / name)
        if not w:
            print(f"{name}: no readable images")
            continue
        print(f"\n[{name}] {len(w)} images")
        print("  file types      :", dict(exts))
        print(f"  width  min/median/max : {min(w)} / {int(np.median(w))} / {max(w)}")
        print(f"  height min/median/max : {min(h)} / {int(np.median(h))} / {max(h)}")
        print(f"  file size KB min/median/max : {min(s):.0f} / {np.median(s):.0f} / {max(s):.0f}")
    print("\nIf real and fake differ a lot in file type, resolution or file size,")
    print("a model may be using that shortcut instead of the face itself.")


if __name__ == "__main__":
    main()