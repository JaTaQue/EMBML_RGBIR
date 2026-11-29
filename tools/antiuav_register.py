"""Step 3: registration fit, the two gates, background check, mutation tests and overlays.

    python tools/antiuav_register.py [--data <data folder>] [--workers 6] [--skip-bg]

1. Per video: fit IR = s*RGB + t from the drone box centres (antiuav_lib.fit, decision D2).
2. Gates (D0a, D1): kept iff median residual <= 5 px AND s plausible. The s rule was written to
   anti-uav-decisions.md before this script was first run.
3. Background check (tools/antiuav_bgshift.py) on the kept videos, 6 frames each, on the warped RGB vs IR.
   Report only if the calibration (prep/bg_calibration.txt) says NOT RELIABLE (D4).
4. Mutation tests (D6) on one kept video, in memory (nothing under raw/ is touched).
5. Overlay pictures of the best, median and worst kept video.

Writes <data>/anti-uav/videos.csv (one row per video, needs prep/audit_videos.csv from antiuav_audit.py),
prep/fits.csv, prep/bg_check.csv, prep/mutation.txt, prep/overlays/*.jpg.
"""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from common import data_dir
from antiuav_lib import W, H, MAX_RES, fit, plausible, load, rect, list_videos, recording, valid_rgb_rect, centre
import antiuav_bgshift as bgs

BG_TOL = 3.0     # D5
NFR = 6


def read_frames(path, idx, size):
    cap = cv2.VideoCapture(str(path))
    out = {}
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if ok:
            out[i] = cv2.resize(im, size) if size else im
    cap.release()
    return out


def warp_pair(d, frames, s, tx, ty, dxy=(0, 0)):
    """[(gray warped RGB, gray IR)] for the frames, and the valid mask. dxy shifts the RGB (mutation M1)."""
    M = np.float32([[s, 0, tx + dxy[0]], [0, s, ty + dxy[1]]])
    v = read_frames(d / "visible.mp4", frames, None)
    ir = read_frames(d / "infrared.mp4", frames, (W, H))
    x0, y0, x1, y1 = valid_rgb_rect(s, tx + dxy[0], ty + dxy[1])
    mask = np.zeros((H, W), bool)
    mask[max(0, int(np.ceil(y0))):min(H, int(y1)), max(0, int(np.ceil(x0))):min(W, int(x1))] = True
    pairs = []
    for i in frames:
        if i in v and i in ir:
            w = cv2.warpAffine(v[i], M, (W, H))
            pairs.append((cv2.cvtColor(w, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ir[i], cv2.COLOR_BGR2GRAY)))
    return pairs, mask


def pick(per_frame):
    ks = sorted(per_frame)
    return [ks[int(k)] for k in np.linspace(0, len(ks) - 1, NFR)]


def bgcheck(job):
    sp, v, d, f = job
    try:
        pairs, mask = warp_pair(d, pick(f["per_frame"]), f["s"], f["tx"], f["ty"])
        r = bgs.bg_shift_video([p[0] for p in pairs], [p[1] for p in pairs], mask)
        return v, r
    except Exception as e:  # report, do not stop
        return v, dict(dx=np.nan, dy=np.nan, norm=np.nan, n_used=0, err=str(e))


def overlay(d, f, name, out):
    i = sorted(f["per_frame"])[len(f["per_frame"]) // 2]
    ir, vi = load(d)
    pairs, mask = warp_pair(d, [i], f["s"], f["tx"], f["ty"])
    g_rgb = cv2.cvtColor(pairs[0][0], cv2.COLOR_GRAY2BGR)
    g_ir = cv2.cvtColor(pairs[0][1], cv2.COLOR_GRAY2BGR)
    a, b = ir["gt_rect"][i], vi["gt_rect"][i]
    bx = [b[0] * f["s"] + f["tx"], b[1] * f["s"] + f["ty"], b[2] * f["s"], b[3] * f["s"]]
    for im in (g_rgb, g_ir):
        cv2.rectangle(im, (int(a[0]), int(a[1])), (int(a[0] + a[2]), int(a[1] + a[3])), (0, 255, 0), 1)   # IR box, green
        cv2.rectangle(im, (int(bx[0]), int(bx[1])), (int(bx[0] + bx[2]), int(bx[1] + bx[3])), (0, 0, 255), 1)  # RGB box mapped, red
    pic = np.hstack([g_rgb, g_ir])
    cv2.putText(pic, f"{name} {d.name} f{i} res {f['res']:.2f}px s {f['s']:.4f} (green IR box, red RGB box mapped)", (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.imwrite(str(out), pic)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--skip-bg", action="store_true")
    a = p.parse_args()
    data = data_dir(a.data)
    root, prep = data / "anti-uav", data / "anti-uav" / "prep"
    vids = list_videos(data)
    fits = {}
    for sp, v, d in vids:
        ir, vi = load(d)
        fits[v] = fit(ir, vi)
    all_s = [f["s"] for f in fits.values() if f]
    _, med, mad, lim = plausible(0.333, all_s)
    print(f"s over {len(all_s)} fitted videos: median {med:.4f} MAD {mad:.4f} -> limit +-{lim:.4f}")
    audit = {r["video"]: r for r in csv.DictReader(open(prep / "audit_videos.csv"))}
    tags = {}
    for sp in ("train", "val", "test"):
        tags.update(json.load(open(root / "raw" / "label_new" / f"{sp}.json")))
    rows = []
    for sp, v, d in vids:
        f = fits[v]
        au = audit[v]
        r = dict(video=v, official_split=sp, recording=recording(v), n_frames=au["n_frames"], n_ir=au["n_ir"], n_rgb=au["n_rgb"],
                 n_both=au["n_both"], kept=0, reason="", scale="", tx="", ty="", residual_px="", scale_plausible="",
                 bg_shift_px="", bg_flag="", challenge_tags=" ".join(tags.get(v, [])), pairs_used="", rgb_centre_spread_px="")
        if f is None:
            r["reason"] = "fewer than 20 frames with the drone in both IR and RGB"
        else:
            ok, *_ = plausible(f["s"], all_s)
            r.update(scale=round(f["s"], 5), tx=round(f["tx"], 3), ty=round(f["ty"], 3), residual_px=round(f["res"], 3),
                     scale_plausible=int(ok), pairs_used=f["n"], rgb_centre_spread_px=round(f["spread"], 1))
            bad = []
            if f["res"] > MAX_RES:
                bad.append(f"residual {f['res']:.1f} px > {MAX_RES:g}")
            if not ok:
                bad.append(f"scale {f['s']:.4f} implausible")
            r["reason"] = "; ".join(bad)
            r["kept"] = int(not bad)
        rows.append(r)
    byv = {r["video"]: r for r in rows}
    kept = [(sp, v, d, fits[v]) for sp, v, d in vids if byv[v]["kept"]]
    print(f"kept {len(kept)} of {len(vids)}")
    with open(prep / "fits.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "s", "tx", "ty", "median_residual", "pairs", "spread"])
        for v, f in fits.items():
            if f:
                w.writerow([v, f["s"], f["tx"], f["ty"], f["res"], f["n"], f["spread"]])
    # background check (report only if the calibration says NOT RELIABLE)
    cal = (prep / "bg_calibration.txt").read_text()
    reliable = "NOT RELIABLE" not in cal and "RELIABLE" in cal
    if not a.skip_bg:
        with Pool(a.workers) as pool:
            res = dict(pool.map(bgcheck, kept, chunksize=2))
        with open(prep / "bg_check.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["video", "dx", "dy", "norm", "n_used"])
            for v, r in res.items():
                w.writerow([v, r["dx"], r["dy"], r["norm"], r["n_used"]])
                byv[v]["bg_shift_px"] = "" if np.isnan(r["norm"]) else round(r["norm"], 2)
                # n_used = 0: no frame had a usable peak (flat background), so there is nothing to compare
                byv[v]["bg_flag"] = "no_signal" if r["n_used"] == 0 else int(r["norm"] > BG_TOL)
    # mutation tests on the kept video with the median residual
    ks = sorted(kept, key=lambda k: k[3]["res"])
    # the video for M1: a kept video where the checker had a signal (n_used >= 3), smallest background shift; the sky
    # videos give the checker nothing to measure. If there is none, the median-residual video is used.
    cand = [k for k in ks if not a.skip_bg and res[k[1]]["n_used"] >= 3]
    sp, v, d, f = min(cand, key=lambda k: res[k[1]]["norm"]) if cand else ks[len(ks) // 2]
    out = [f"mutation tests on {v} (kept, median residual {f['res']:.2f} px), in memory, raw untouched",
           f"background checker reliable by calibration: {reliable} (it is report only if not)"]
    ir, vi = load(d)
    n = min(len(ir["exist"]), len(vi["exist"]))
    # M1: RGB pixels shifted by 10 px, boxes unchanged. The drone-centre fit does not use pixels.
    out.append(f"M1 shift RGB pixels by (+10, 0): drone-centre residual unchanged {f['res']:.2f} px -> the 5 px gate cannot see it")
    fr = pick(f["per_frame"])
    pairs0, mask = warp_pair(d, fr, f["s"], f["tx"], f["ty"])
    r0 = bgs.bg_shift_video([p[0] for p in pairs0], [p[1] for p in pairs0], mask)
    pairs, mask1 = warp_pair(d, fr, f["s"], f["tx"], f["ty"], dxy=(10, 0))
    r1 = bgs.bg_shift_video([p[0] for p in pairs], [p[1] for p in pairs], mask1)
    out.append(f"   background checker before: dx {r0['dx']:.2f} dy {r0['dy']:.2f} (n_used {r0['n_used']}); after: dx {r1['dx']:.2f} dy {r1['dy']:.2f} (n_used {r1['n_used']}); change in dx {r1['dx'] - r0['dx']:.2f} px (expected -10)")
    flagged = r1["norm"] > BG_TOL and abs((r1["dx"] - r0["dx"]) + 10) < 3 and r1["n_used"] > 0
    out.append(f"   flagged by checker (|shift| > {BG_TOL} px and change within 3 px of 10): {flagged}")
    # M2: the RGB boxes of the second half of the frames moved by 10 px, refit with the same rule
    vi2 = json.loads(json.dumps(vi))
    for i in range(n // 2, n):
        if vi2["exist"][i] and len(vi2["gt_rect"][i]) == 4:
            vi2["gt_rect"][i][0] += 10
    f2 = fit(ir, vi2)
    gate = f2["res"] > MAX_RES
    out.append(f"M2 shift RGB boxes of the second half by +10 px: residual {f['res']:.2f} -> {f2['res']:.2f} px, 5 px gate fails it: {gate}")
    for k in (20, 40):
        vi3 = json.loads(json.dumps(vi))
        for i in range(n // 2, n):
            if vi3["exist"][i] and len(vi3["gt_rect"][i]) == 4:
                vi3["gt_rect"][i][0] += k
        out.append(f"   (extra) second half shifted by +{k} px: residual {fit(ir, vi3)['res']:.2f} px")
    out.append("A constant shift of boxes AND pixels together is absorbed by tx, ty: no check can see it, not tested.")
    (prep / "mutation.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    # overlays: best, median, worst kept
    (prep / "overlays").mkdir(exist_ok=True)
    for name, k in (("best", ks[0]), ("median", ks[len(ks) // 2]), ("worst", ks[-1])):
        overlay(k[2], k[3], name, prep / "overlays" / f"{name}_{k[1]}.jpg")
    with open(root / "videos.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (prep / "gate_summary.txt").write_text(
        f"s median {med:.4f} MAD {mad:.4f} limit +-{lim:.4f}\nvideos {len(rows)}, kept {len(kept)}\n"
        + "\n".join(f"{k}: {sum(1 for r in rows if k in r['reason'])}" for k in ("fewer than 20", "residual", "implausible")) + "\n")
    print(f"wrote {root / 'videos.csv'}")


if __name__ == "__main__":
    main()
