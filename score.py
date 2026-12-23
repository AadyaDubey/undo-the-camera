#!/usr/bin/env python3
"""Score a submission for "Undo the Camera".

    .venv/bin/python score.py --split train --sub submissions/my_train
    .venv/bin/python score.py --split test  --sub submissions/my_test    # needs _organizer/private

A submission folder holds forensics.csv plus one <id>.npz per image with
    restore : float array (192, 192, 3), linear scale (0 = black level, 1 = white level)
    edges   : bool array (192, 192), True on object boundaries
"""
import argparse
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
BORDER = 4          # pixels ignored at the image border for restoration and edges
EDGE_TOL = 2        # boundary matching radius in pixels
PSNR_LO, PSNR_HI = 22.0, 38.0   # restoration score is 0 at PSNR_LO and 100 at PSNR_HI


def read_csv(path):
    with open(path) as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def num(r, k, default=np.nan):
    try:
        v = r.get(k, "")
        return float(v) if v not in ("", None) else default
    except (TypeError, ValueError):
        return default


def logratio_score(pred, true, tol=np.log(2)):
    """1 when exact, 0 when off by a factor of 2 or more."""
    if not np.isfinite(pred) or pred <= 0:
        return 0.0
    return max(0.0, 1.0 - abs(np.log(pred / true)) / tol)


def light_vec(az, el):
    az, el = np.deg2rad(az), np.deg2rad(el)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def balanced_acc_corrected(y, yhat):
    """Balanced accuracy, rescaled so that chance (or a constant guess) gives 0."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    accs = [np.mean(yhat[y == c] == c) for c in np.unique(y)]
    k = len(accs)
    return max(0.0, (np.mean(accs) - 1.0 / k) / (1.0 - 1.0 / k)) if k > 1 else float(np.mean(accs))


def forensics(ids, truth, sub):
    cfa_y, cfa_p, al_y, al_p, in_y, in_p = [], [], [], [], [], []
    blur, noise, light, freq = [], [], [], []
    for i in ids:
        t, p = truth[i], sub.get(i, {})
        cfa_y.append(t["cfa"]); cfa_p.append(str(p.get("cfa", "")).strip().upper())
        al_y.append(int(t["aliased"])); al_p.append(int(num(p, "aliased", 0) >= 0.5))
        has, pred_has = int(t["interference"]), int(num(p, "interference", 0) >= 0.5)
        in_y.append(has); in_p.append(pred_has)
        if has:
            f, fh = np.array([num(t, "fx"), num(t, "fy")]), np.array([num(p, "fx"), num(p, "fy")])
            if pred_has and np.all(np.isfinite(fh)):
                d = min(np.linalg.norm(fh - f), np.linalg.norm(fh + f))   # (fx,fy) and (-fx,-fy) are the same wave
                freq.append(max(0.0, 1.0 - d / 0.015))
            else:
                freq.append(0.0)
        bt = str(p.get("blur_type", "")).strip().lower()
        if bt != t["blur_type"]:
            blur.append(0.0)
        elif bt == "gaussian":
            blur.append(logratio_score(num(p, "blur_sigma"), num(t, "blur_sigma")))
        else:
            a, ah = num(t, "motion_angle"), num(p, "motion_angle")
            dang = abs((ah - a + 90) % 180 - 90) if np.isfinite(ah) else 90.0
            blur.append(0.5 * logratio_score(num(p, "motion_len"), num(t, "motion_len"))
                        + 0.5 * max(0.0, 1.0 - dang / 20.0))
        noise.append(logratio_score(num(p, "noise_sigma"), num(t, "noise_sigma")))
        az, el = num(p, "light_az"), num(p, "light_el")
        if np.isfinite(az) and np.isfinite(el):
            c = np.clip(light_vec(az, el) @ light_vec(num(t, "light_az"), num(t, "light_el")), -1, 1)
            light.append(max(0.0, 1.0 - np.degrees(np.arccos(c)) / 20.0))
        else:
            light.append(0.0)
    comp = {
        "cfa": balanced_acc_corrected(cfa_y, cfa_p),
        "blur": float(np.mean(blur)),
        "aliased": balanced_acc_corrected(al_y, al_p),
        "interference": 0.5 * balanced_acc_corrected(in_y, in_p) + 0.5 * (float(np.mean(freq)) if freq else 1.0),
        "noise": float(np.mean(noise)),
        "light": float(np.mean(light)),
    }
    return 100 * float(np.mean(list(comp.values()))), comp


def psnr(x, y):
    b = BORDER
    x = np.nan_to_num(np.asarray(x, np.float64))[b:-b, b:-b]
    y = np.asarray(y, np.float64)[b:-b, b:-b]
    mse = np.mean((np.clip(x, 0, 1) - y) ** 2)
    return float(min(60.0, 10 * np.log10(1.0 / max(mse, 1e-12))))


def edge_f1(pred, gt, r=EDGE_TOL):
    """Boundary F1 with one-to-one matching within radius r (greedy, nearest offsets first)."""
    b = BORDER
    P = np.zeros_like(gt, bool)
    P[b:-b, b:-b] = np.asarray(pred, bool)[b:-b, b:-b]
    G = np.zeros_like(gt, bool)
    G[b:-b, b:-b] = gt[b:-b, b:-b]
    n_p, n_g = P.sum(), G.sum()
    if n_p == 0 or n_g == 0:
        return 0.0
    um_p, um_g = P.copy(), G.copy()
    H, W = G.shape
    offs = sorted([(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= r * r],
                  key=lambda o: o[0] ** 2 + o[1] ** 2)
    matched = 0
    for dy, dx in offs:
        sh = np.zeros_like(um_p)           # sh[i, j] = um_p[i + dy, j + dx]
        ys, yd = slice(max(dy, 0), H + min(dy, 0)), slice(max(-dy, 0), H + min(-dy, 0))
        xs, xd = slice(max(dx, 0), W + min(dx, 0)), slice(max(-dx, 0), W + min(-dx, 0))
        sh[yd, xd] = um_p[ys, xs]
        m = um_g & sh
        if not m.any():
            continue
        gi, gj = np.nonzero(m)
        um_g[gi, gj] = False
        um_p[gi + dy, gj + dx] = False
        matched += len(gi)
    prec, rec = matched / n_p, matched / n_g
    return 0.0 if matched == 0 else float(2 * prec * rec / (prec + rec))


def score(ids, truth, sub, sub_dir, gt_dir):
    F, comp = forensics(ids, truth, sub)
    ps, f1s, missing = [], [], 0
    for i in ids:
        gt = np.load(os.path.join(gt_dir, i + ".npz"))
        path = os.path.join(sub_dir, i + ".npz")
        if not os.path.exists(path):
            missing += 1
            ps.append(0.0)
            f1s.append(0.0)
            continue
        s = np.load(path)
        rest = s["restore"] if "restore" in s else None
        ps.append(psnr(rest, gt["target"]) if rest is not None and rest.shape == gt["target"].shape else 0.0)
        e = s["edges"] if "edges" in s else None
        f1s.append(edge_f1(e, gt["edges"]) if e is not None and e.shape == gt["edges"].shape else 0.0)
    mean_psnr = float(np.mean(ps))
    R = 100 * float(np.clip((mean_psnr - PSNR_LO) / (PSNR_HI - PSNR_LO), 0, 1))
    E = 100 * float(np.mean(f1s))
    final = 0.3 * F + 0.4 * R + 0.3 * E
    return dict(final=final, forensics=F, restore=R, psnr=mean_psnr, edges=E, comp=comp, missing=missing, n=len(ids))


def report(name, res):
    c = res["comp"]
    print(f"[{name}] n={res['n']}  FINAL {res['final']:.2f}")
    print(f"   forensics {res['forensics']:.1f}  (cfa {100*c['cfa']:.0f} | blur {100*c['blur']:.0f} | aliased "
          f"{100*c['aliased']:.0f} | interference {100*c['interference']:.0f} | noise {100*c['noise']:.0f} | "
          f"light {100*c['light']:.0f})")
    print(f"   restore   {res['restore']:.1f}  (mean PSNR {res['psnr']:.2f} dB)")
    print(f"   edges     {res['edges']:.1f}  (mean boundary F1 x100)")
    if res["missing"]:
        print(f"   WARNING: {res['missing']} image files missing (scored as 0)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--sub", required=True, help="submission folder")
    a = ap.parse_args()
    sub = read_csv(os.path.join(a.sub, "forensics.csv"))
    if a.split == "train":
        truth = read_csv(os.path.join(ROOT, "data", "train", "labels.csv"))
        report("train", score(sorted(truth), truth, sub, a.sub, os.path.join(ROOT, "data", "train")))
    else:
        pv = os.path.join(ROOT, "_organizer", "private")
        if not os.path.exists(os.path.join(pv, "test_labels.csv")):
            raise SystemExit("Test answers are not released yet. Score on train for now, and keep your test "
                             "submission: it can be scored once _organizer/private/ is published.")
        truth = read_csv(os.path.join(pv, "test_labels.csv"))
        for split in ("public", "private"):
            ids = sorted(i for i, r in truth.items() if r["split"] == split)
            report(split, score(ids, truth, sub, a.sub, os.path.join(pv, "test")))


if __name__ == "__main__":
    main()
