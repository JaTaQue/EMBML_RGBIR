"""Background shift checker between an RGB and an IR image on the same 640x512 grid.

Estimates the residual translation from edge structure of the BACKGROUND, not
the drone. Method: grayscale -> Gaussian blur (sigma 1) -> Sobel gradient
magnitude -> clip at the 99th percentile of valid pixels, scale to 0..1 ->
subtract valid mean, zero outside valid_mask -> Hanning window ->
cv2.phaseCorrelate (sub-pixel peak). The mask is also eroded slightly so the
border of a warped image does not leave a gradient ridge.

Sign convention: (dx, dy) is the shift in IR pixels to APPLY TO THE RGB IMAGE
so it matches IR. Positive dx = RGB content moves right, positive dy = down.
Verified by the synthetic test (--selftest).

API:
  bg_shift(rgb_gray, ir_gray, valid_mask=None) -> dict(dx, dy, response)
  bg_shift_video(rgb_frames, ir_frames, valid_mask=None) -> dict(dx, dy, norm, n_used)
    median over frames whose response >= MIN_RESPONSE (0.05); if none pass,
    all frames are used and n_used is 0.

Run:
  python tools/antiuav_bgshift.py --selftest
  python tools/antiuav_bgshift.py --calibrate [--data DATA] [--out-dir DIR]
DATA defaults to $EMBML_DATA. Calibration uses RGBT-Tiny TRAIN clips only
(splits/v4/assignment.csv, dataset=rgbt, split=train); default DIR=<DATA>/anti-uav/prep.
"""
import argparse, csv, os, sys
import numpy as np
import cv2

MIN_RESPONSE = 0.05
VERDICT_MEDIAN, VERDICT_P90 = 1.5, 3.0


def _edge_map(g, valid):
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.magnitude(gx, gy)
    v = m[valid]
    if v.size < 100:
        return np.zeros_like(m)
    hi = np.percentile(v, 99)
    if hi <= 0:
        return np.zeros_like(m)
    m = np.clip(m / hi, 0, 1)
    m = m - m[valid].mean()
    m[~valid] = 0
    return m


def bg_shift(rgb_gray, ir_gray, valid_mask=None):
    h, w = rgb_gray.shape
    valid = np.ones((h, w), bool) if valid_mask is None else valid_mask.astype(bool)
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if valid.sum() < 1000:
        return dict(dx=0.0, dy=0.0, response=0.0)
    a = _edge_map(rgb_gray, valid)
    b = _edge_map(ir_gray, valid)
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
    return dict(dx=float(dx), dy=float(dy), response=float(resp))


def bg_shift_video(rgb_gray_frames, ir_gray_frames, valid_mask=None):
    rs = [bg_shift(a, b, valid_mask) for a, b in zip(rgb_gray_frames, ir_gray_frames)]
    good = [r for r in rs if r["response"] >= MIN_RESPONSE]
    n_used = len(good)
    use = good if good else rs
    dx = float(np.median([r["dx"] for r in use]))
    dy = float(np.median([r["dy"] for r in use]))
    return dict(dx=dx, dy=dy, norm=float(np.hypot(dx, dy)), n_used=n_used)


def _shift_img(g, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = g.shape
    out = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.full((h, w), 255, np.uint8)
    m = cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return out, m


def selftest(g):
    for d in [(4, 0), (0, 6), (-5, 3)]:
        sh, m = _shift_img(g, *d)
        r = bg_shift(g, sh, None)  # IR = shifted RGB -> expect +d
        print("selftest applied", d, "recovered", round(r["dx"], 2), round(r["dy"], 2))


def _clips(data, repo):
    p = os.path.join(repo, "splits", "v4", "assignment.csv")
    with open(p) as f:
        return [r["clip"] for r in csv.DictReader(f) if r["dataset"] == "rgbt" and r["split"] == "train"]


def _frames(data, clip, n=6):
    d = os.path.join(data, "rgbt-tiny", "raw", "images", clip)
    names = sorted(os.listdir(os.path.join(d, "00")))
    idx = np.unique(np.linspace(0, len(names) - 1, n).round().astype(int))
    R, I = [], []
    for i in idx:
        a = cv2.imread(os.path.join(d, "00", names[i]), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(os.path.join(d, "01", names[i]), cv2.IMREAD_GRAYSCALE)
        if a is None or b is None:
            continue
        if a.shape != (512, 640):
            a = cv2.resize(a, (640, 512))
        if b.shape != (512, 640):
            b = cv2.resize(b, (640, 512))
        R.append(a); I.append(b)
    return R, I


def calibrate(data, out_dir):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    clips = _clips(data, repo)
    os.makedirs(out_dir, exist_ok=True)
    rows, cache = [], {}
    for c in clips:
        R, I = _frames(data, c)
        cache[c] = (R, I)
        r = bg_shift_video(R, I)
        rows.append((c, r["dx"], r["dy"], r["norm"], r["n_used"]))
    with open(os.path.join(out_dir, "bg_calibration.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["clip", "dx", "dy", "norm", "n_used"])
        for r in rows:
            w.writerow([r[0]] + [f"{x:.3f}" for x in r[1:4]] + [r[4]])
    norms = np.array([r[3] for r in rows])
    med, p90 = float(np.median(norms)), float(np.percentile(norms, 90))
    ok = med <= VERDICT_MEDIAN and p90 <= VERDICT_P90
    lines = [f"clips: {len(rows)}", f"median norm: {med:.3f} px", f"p90 norm: {p90:.3f} px",
             f"clips with n_used==0: {sum(1 for r in rows if r[4]==0)}",
             f"clips with norm>3: {int((norms>3).sum())}",
             "RELIABLE" if ok else "NOT RELIABLE", "", "known-shift recovery (RGB shifted, 20 clips):"]
    sub = clips[:: max(1, len(clips) // 20)][:20]
    for d in [(4, 0), (0, 6), (10, 10)]:
        rec = []
        for c in sub:
            R, I = cache[c]
            pairs = [_shift_img(a, *d) for a in R]
            sR = [p[0] for p in pairs]
            m = np.logical_and.reduce([p[1] for p in pairs])
            # RGB shifted by d is the input; IR stays as the reference (aligned original).
            # The shift to apply to the shifted RGB is -d, relative to the aligned baseline.
            r = bg_shift_video(sR, I, m)
            rec.append((r["dx"], r["dy"]))
        rec = np.array(rec)
        # baseline residual of each clip removed so the table tests the method, not the data
        base = np.array([[rows[clips.index(c)][1], rows[clips.index(c)][2]] for c in sub])
        net = rec - base
        exp = np.array([-d[0], -d[1]])
        err = np.hypot(*(net - exp).T)
        lines.append(f"applied RGB shift {d}: expected recovered {tuple(exp)}; median recovered "
                     f"({np.median(net[:,0]):.2f}, {np.median(net[:,1]):.2f}); median abs err {np.median(err):.2f} px "
                     f"(raw median ({np.median(rec[:,0]):.2f}, {np.median(rec[:,1]):.2f}))")
    open(os.path.join(out_dir, "bg_calibration.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data", default=os.environ.get("EMBML_DATA"))
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    if a.selftest:
        R, I = _frames(a.data, _clips(a.data, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))[0], 1)
        selftest(R[0])
    if a.calibrate:
        calibrate(a.data, a.out_dir or os.path.join(a.data, "anti-uav", "prep"))
