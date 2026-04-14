# -*- coding: utf-8 -*-
"""
Recolor the existing latency plot without re-running training.

Maps the old bar colors to the new target palette.
"""
from PIL import Image

INPUT_PATH = "latency_comparison_across_datasets.png"
OUTPUT_PATH = "latency_comparison_across_datasets_recolor.png"

# Old -> new color mapping (RGB)
COLOR_MAP = {
    (31, 119, 180): (31, 119, 180),  # blue stays the same
    (255, 127, 14): (217, 95, 2),    # orange -> darker orange
    (227, 119, 194): (204, 121, 167),# pink -> muted pink
}

TOL = 8  # tolerance per channel


def _close(c1, c2, tol=TOL):
    return all(abs(a - b) <= tol for a, b in zip(c1, c2))


def main():
    img = Image.open(INPUT_PATH).convert("RGB")
    px = img.load()
    w, h = img.size

    for y in range(h):
        for x in range(w):
            rgb = px[x, y]
            for src, dst in COLOR_MAP.items():
                if _close(rgb, src):
                    px[x, y] = dst
                    break

    img.save(OUTPUT_PATH)
    print(f"Saved -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
