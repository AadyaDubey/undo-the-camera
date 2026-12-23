#!/usr/bin/env python3
"""A deliberately weak baseline that follows the rules (numpy only). Beat it.

    .venv/bin/python baseline.py --split train --out submissions/baseline_train
    .venv/bin/python score.py    --split train --sub submissions/baseline_train

What it does: assumes RGGB, bilinear demosaic, no denoising, no deblurring, no notch,
Sobel magnitude + a global threshold for edges, and constant guesses for the forensics.
"""
import argparse
import csv
import glob
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
BLACK, WHITE = 64, 1023


def conv2(img, k):
    """'same' 2-D correlation with reflect padding (k is small and odd)."""
    kh, kw = k.shape
    P = np.pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")
    out = np.zeros_like(img, dtype=np.float64)
    for dy in range(kh):
        for dx in range(kw):
            if k[dy, dx] != 0:
                out += k[dy, dx] * P[dy:dy + img.shape[0], dx:dx + img.shape[1]]
    return out


def demosaic_bilinear(lin, pattern="RGGB"):
    H, W = lin.shape
    ii, jj = np.mgrid[0:H, 0:W]
    site = np.array(list(pattern)).reshape(2, 2)[ii % 2, jj % 2]
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4.0
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4.0
    out = np.zeros((H, W, 3))
    for c, name in enumerate("RGB"):
        out[..., c] = conv2(np.where(site == name, lin, 0.0), k_g if name == "G" else k_rb)
    return out


def sobel_edges(rgb, keep=0.08):
    g = rgb.mean(axis=2)
    gx = conv2(g, np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float))
    gy = conv2(g, np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float))
    mag = np.hypot(gx, gy)
    return mag > np.quantile(mag, 1 - keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(ROOT, "data", a.split, "*.npz")))
    rows = []
    for f in files:
        img_id = os.path.basename(f)[:-4]
        lin = (np.load(f)["raw"].astype(np.float64) - BLACK) / (WHITE - BLACK)
        rgb = demosaic_bilinear(lin, "RGGB")
        np.savez_compressed(os.path.join(a.out, img_id + ".npz"),
                            restore=np.clip(rgb, 0, 1).astype(np.float32), edges=sobel_edges(rgb))
        rows.append([img_id, "RGGB", "gaussian", 1.0, "", "", 0, 0, "", "", 0.01, 0.0, 50.0])
    with open(os.path.join(a.out, "forensics.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "cfa", "blur_type", "blur_sigma", "motion_len", "motion_angle", "aliased",
                    "interference", "fx", "fy", "noise_sigma", "light_az", "light_el"])
        w.writerows(rows)
    print(f"wrote {len(rows)} images to {a.out}")


if __name__ == "__main__":
    main()
