"""Start point of a mid-fusion model: the IR path from a trained IR-only model, the RGB path from a trained RGB-only model, fusion convolutions = identity on IR.

    python tools/make_midfusion_init.py --ir runs/ir_uavcb_sgd_e60_s0/weights/best.pt --rgb runs/rgb_own_uavcb_e30_s0/weights/best.pt --out weights/midfusion_uavcb_s0.pt

See tools/midfusion.py. The output gives the same boxes as the IR model whatever the RGB is (checked below by comparing the raw outputs).
"""
import argparse
import copy
from pathlib import Path

import torch
from ultralytics import YOLO

from midfusion import LAST_BACKBONE, MidFusionModel


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ir", required=True); p.add_argument("--rgb", required=True); p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    ir, rgb = YOLO(a.ir), YOLO(a.rgb)
    ir_net, rgb_net = ir.model.float().eval(), rgb.model.float().eval()
    mf = MidFusionModel(ir_net.yaml, ch=4, nc=len(ir_net.names), verbose=False)
    mf.model[-1] = copy.deepcopy(ir_net.model[-1])                                       # the trained head keeps its own class-branch width (80, from the COCO start)
    mf.stride = ir_net.stride
    mf.model.load_state_dict(ir_net.model.state_dict())                                  # IR path, neck and head: the IR model
    src = {k: v for k, v in rgb_net.model.state_dict().items() if int(k.split(".")[0]) <= LAST_BACKBONE}
    missing = mf.rgb_stream.load_state_dict(src, strict=True)                            # RGB path: the RGB model's backbone
    mf.names = ir_net.names
    mf.eval()
    torch.manual_seed(0)
    irp = torch.rand(1, 1, 512, 640)
    with torch.no_grad():
        a_ = ir_net(irp.repeat(1, 3, 1, 1)); b_ = mf(torch.cat([torch.rand(1, 3, 512, 640), irp], 1)); c_ = mf(torch.cat([torch.zeros(1, 3, 512, 640), irp], 1))
    a_, b_, c_ = [t[0] if isinstance(t, (list, tuple)) else t for t in (a_, b_, c_)]
    print(f"check: max |IR model - mid-fusion start| = {float((a_ - b_).abs().max()):.2e}; random RGB vs zero RGB: {float((b_ - c_).abs().max()):.2e}")
    ir.model = mf
    out.parent.mkdir(parents=True, exist_ok=True)
    ir.save(out)
    print("params M:", round(sum(p.numel() for p in mf.parameters()) / 1e6, 2), "->", out)


if __name__ == "__main__":
    main()
