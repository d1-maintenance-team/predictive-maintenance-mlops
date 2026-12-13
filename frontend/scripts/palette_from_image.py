"""Derive a palette from a source image (render, product photo, brand asset)
and snap each dominant colour to the nearest step of the Radix Colors scales.

Usage:
  pip install opencv-python-headless pillow numpy
  npm i -D @radix-ui/colors          # provides the scale CSS files
  python palette_from_image.py path/to/image.webp [--k 10] [--radix node_modules/@radix-ui/colors]

Prints, for each cluster ordered by share of pixels:
  sampled hex, share %, two nearest Radix steps (scale/step hex)
"""
import argparse
import re
from pathlib import Path

try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
from PIL import Image


def radix_steps(radix_dir: Path) -> list[tuple[str, str]]:
    steps = []
    for css in radix_dir.glob("*.css"):
        if "alpha" in css.name or "p3" in css.name:
            continue
        for name, hexv in re.findall(r"--([a-z]+-\d+):\s*(#[0-9a-f]{6})", css.read_text()):
            steps.append((f"{css.stem}/{name}", hexv))
    if not steps:
        raise SystemExit(f"No Radix scale CSS found in {radix_dir}. Run: npm i -D @radix-ui/colors")
    return steps


def to_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--radix", default="node_modules/@radix-ui/colors")
    a = ap.parse_args()

    img = Image.open(a.image).convert("RGB")
    img.thumbnail((440, 440))
    px = np.asarray(img).reshape(-1, 3).astype(np.float32)
    if cv2 is not None:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, labels, centres = cv2.kmeans(px, a.k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        labels = labels.flatten()
    else:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=a.k, n_init=5, random_state=42).fit(px)
        labels, centres = km.labels_, km.cluster_centers_
    counts = np.bincount(labels)
    steps = radix_steps(Path(a.radix))
    for i in np.argsort(-counts):
        c = centres[i]
        hexc = "#%02x%02x%02x" % tuple(int(v) for v in c)
        best = sorted(steps, key=lambda s: np.linalg.norm(to_rgb(s[1]) - c))[:2]
        print(f"{hexc}  {counts[i] / len(px) * 100:5.1f}%  ->  " + "  |  ".join(f"{n} {h}" for n, h in best))


if __name__ == "__main__":
    main()
