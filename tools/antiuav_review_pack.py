"""Step 10: smoke test and review pictures: training-batch image, contact sheet, worst cases, channel-order check.

    python tools/antiuav_review_pack.py [--data <data folder>] [--seed 0]

Writes <data>/anti-uav/review_pack/: smoke_batch.png (8 train frames of the v5 list, 4 Auav + 4 RGBT-Tiny, boxes drawn
from the label files, left RGB right IR), contact_sheet.png (20 random kept frames, seed written in the file name and
in smoke_test.txt), worst_cases.png (6 kept videos closest to the 5 px limit, overlays), smoke_test.txt (channel
order check against the source video). Reads only train data.
"""

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

from common import data_dir
from antiuav_lib import W, H, valid_rgb_rect

ROOT = Path(__file__).resolve().parents[1]


def boxes(label):
    out = []
    for l in Path(label).read_text().splitlines():
        c, x, y, w, h = l.split()
        x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
        out.append((int(c), int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2)))
    return out


def tile(png, label, small=(320, 256), title=""):
    im = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)           # array order R, G, B, IR as written
    rgb = cv2.cvtColor(im[:, :, :3], cv2.COLOR_RGB2BGR)       # to BGR for display
    ir = cv2.cvtColor(im[:, :, 3], cv2.COLOR_GRAY2BGR)
    for p in (rgb, ir):
        for c, x0, y0, x1, y1 in boxes(label):
            cv2.rectangle(p, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (0, 255, 0), 1)
    t = np.hstack([cv2.resize(rgb, small), cv2.resize(ir, small)])
    cv2.putText(t, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    data = data_dir(a.data)
    root = data / "anti-uav"
    out = root / "review_pack"
    out.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(root / "frames.csv")))
    drone = [r for r in rows if r["drone_in_label"] == "1"]
    rnd = random.Random(a.seed)
    # contact sheet: 20 random kept frames (drone frames and any)
    pick = rnd.sample(rows, 20)
    tiles = []
    for r in pick:
        base = root / "fusion_v5"
        tiles.append(tile(base / "images" / r["video"] / f"{r['frame']}.png", base / "labels" / r["video"] / f"{r['frame']}.txt",
                          title=f"{r['video'][-14:]} f{r['frame']} {'flag' if r['flag'] == '1' else ''}"))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, 20, 2)])
    cv2.imwrite(str(out / "contact_sheet.png"), cv2.resize(sheet, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA))
    # smoke batch from the built v5 train list: 4 auav + 4 rgbt
    fold = data / "rgbt-tiny" / "splits" / "v5" / "labels_v1" / "fusion"
    import os
    lines = [os.path.normpath(os.path.join(fold, l)) for l in (fold / "train.txt").read_text().split()]
    au = [l for l in lines if "anti-uav" in l]
    rg = [l for l in lines if "anti-uav" not in l]
    batch = rnd.sample(au, 4) + rnd.sample(rg, 4)
    ts = []
    for f in batch:
        lab = "labels".join(f.rsplit("images", 1)).rsplit(".", 1)[0] + ".txt"
        ts.append(tile(f, lab, title=Path(f).parent.name + " " + Path(f).stem))
    cv2.imwrite(str(out / "smoke_batch.png"), np.vstack([np.hstack(ts[i:i + 2]) for i in range(0, 8, 2)]))
    # channel order: re-make one frame from the source video and compare, and a sky frame (blue should exceed red)
    r = next(x for x in drone if x["video"] == drone[0]["video"])
    vid = r["video"]
    vrow = next(x for x in csv.DictReader(open(root / "videos.csv")) if x["video"] == vid)
    folder = next(root / "raw" / sp / vid for sp in ("train", "val", "test") if (root / "raw" / sp / vid).is_dir())
    i = int(r["frame"])
    cap = cv2.VideoCapture(str(folder / "visible.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, bgr = cap.read()
    s, tx, ty = float(vrow["scale"]), float(vrow["tx"]), float(vrow["ty"])
    mine = cv2.warpAffine(cv2.GaussianBlur(bgr, (0, 0), 0.4 / s), np.float32([[s, 0, tx], [0, s, ty]]), (W, H))
    png = cv2.imread(str(root / "fusion_v5" / "images" / vid / f"{r['frame']}.png"), cv2.IMREAD_UNCHANGED)
    same_rgb = int((png[:, :, 0] == mine[:, :, 2]).all() and (png[:, :, 1] == mine[:, :, 1]).all() and (png[:, :, 2] == mine[:, :, 0]).all())
    cap = cv2.VideoCapture(str(folder / "infrared.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, irf = cap.read()
    same_ir = int((png[:, :, 3] == cv2.cvtColor(irf, cv2.COLOR_BGR2GRAY)).all())
    # the same order on an RGBT-Tiny PNG: channel 3 vs the IR jpg
    tiny = next(l for l in rg)
    t_png = cv2.imread(tiny, cv2.IMREAD_UNCHANGED)
    clip, stem = Path(tiny).parent.name, Path(tiny).stem
    t_ir = cv2.imread(str(data / "rgbt-tiny" / "raw" / "images" / clip / "01" / f"{stem}.jpg"), cv2.IMREAD_GRAYSCALE)
    t_rgb = cv2.imread(str(data / "rgbt-tiny" / "raw" / "images" / clip / "00" / f"{stem}.jpg"), cv2.IMREAD_COLOR)
    tiny_same = int((t_png[:, :, 3] == t_ir).all() and (t_png[:, :, 0] == t_rgb[:, :, 2]).all())
    ch = []
    for x in drone[:: max(1, len(drone) // 50)]:
        im = cv2.imread(str(root / "fusion_v5" / "images" / x["video"] / f"{x['frame']}.png"), cv2.IMREAD_UNCHANGED)
        ch.append((im[:, :, 0].mean(), im[:, :, 1].mean(), im[:, :, 2].mean(), im[:, :, 3].mean()))
    ch = np.array(ch)
    (out / "smoke_test.txt").write_text(
        f"seed {a.seed} (contact sheet: 20 random kept frames; smoke batch: 4 auav + 4 rgbt from splits/v5 train list)\n"
        f"channel order on disk and in memory after cv2.imread(UNCHANGED): [0]=R [1]=G [2]=B [3]=IR\n"
        f"Anti-UAV {vid} frame {r['frame']}: PNG R,G,B equals the source RGB re-warped (BGR->RGB swapped): {bool(same_rgb)}; PNG IR equals the IR frame: {bool(same_ir)}\n"
        f"RGBT-Tiny {clip}/{stem}: PNG[3] equals the IR jpg and PNG[0] equals the red channel of the RGB jpg: {bool(tiny_same)} (same order as the Anti-UAV PNGs)\n"
        f"mean per channel over {len(ch)} Anti-UAV drone frames: R {ch[:, 0].mean():.1f} G {ch[:, 1].mean():.1f} B {ch[:, 2].mean():.1f} IR {ch[:, 3].mean():.1f}\n"
        "Not run: a real Ultralytics training step (no GPU or training in this task). Boxes in smoke_batch.png are drawn from the label files, not from the Ultralytics loader.\n")
    # worst cases: 6 kept videos closest to the limit (largest residual among kept)
    v = sorted((x for x in csv.DictReader(open(root / "videos.csv")) if x["kept"] == "1"), key=lambda x: -float(x["residual_px"]))[:6]
    ws = []
    for x in v:
        fr = [r for r in rows if r["video"] == x["video"] and r["drone_in_label"] == "1" and r["rgb_visible"] == "1"]
        r = fr[len(fr) // 2]
        base = root / "fusion_v5"
        im = cv2.imread(str(base / "images" / x["video"] / f"{r['frame']}.png"), cv2.IMREAD_UNCHANGED)
        raw = next(root / "raw" / sp / x["video"] for sp in ("train", "val", "test") if (root / "raw" / sp / x["video"]).is_dir())
        import json
        vi = json.load(open(raw / "visible.json"))
        b = vi["gt_rect"][int(r["frame"])]
        s, tx, ty = float(x["scale"]), float(x["tx"]), float(x["ty"])
        rb = (int(b[0] * s + tx), int(b[1] * s + ty), int((b[0] + b[2]) * s + tx), int((b[1] + b[3]) * s + ty))
        rgb = cv2.cvtColor(im[:, :, :3], cv2.COLOR_RGB2BGR)
        ir = cv2.cvtColor(im[:, :, 3], cv2.COLOR_GRAY2BGR)
        for pp in (rgb, ir):
            for c, x0, y0, x1, y1 in boxes(base / "labels" / x["video"] / f"{r['frame']}.txt"):
                cv2.rectangle(pp, (x0, y0), (x1, y1), (0, 255, 0), 1)       # IR label, green
            cv2.rectangle(pp, rb[:2], rb[2:], (0, 0, 255), 1)               # RGB box mapped by the fit, red
        t = np.hstack([cv2.resize(rgb, (320, 256)), cv2.resize(ir, (320, 256))])
        cv2.putText(t, f"{x['video'][-18:]} f{r['frame']} res {float(x['residual_px']):.2f}px s {float(x['scale']):.3f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        ws.append(t)
    cv2.imwrite(str(out / "worst_cases.png"), np.vstack([np.hstack(ws[i:i + 2]) for i in range(0, 6, 2)]))
    print((out / "smoke_test.txt").read_text())


if __name__ == "__main__":
    main()
