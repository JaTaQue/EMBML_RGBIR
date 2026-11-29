"""Make a 4-channel fusion starting point from a TRAINED IR-only model: it starts as exactly that IR model and has to learn to use RGB.

    python tools/make_4ch_from_ir.py --model runs/ir_uavcb_e30_s0/weights/best.pt --out weights/ir2fusion_uavcb_s0.pt

The IR-only models of this project read the IR picture repeated into three channels. So the first layer's three input filters
all see the same picture, and a model that reads IR as ONE channel has the sum of the three filters. The new first layer takes 4 channels
(R, G, B, IR): IR filter = that sum, RGB filters = 0 (--rgb-scale gives them a small share of the old ones instead). With zeros the new model
gives exactly the output of the IR model whatever the RGB is; training then moves the RGB filters away from zero.
Why: the fusion models trained from the generic 4-channel start were worse than IR-only. This tests how much of that is the RGB channels getting
in the way at the start of training. Everything else in the model is the trained IR model, so use it only on the same task.
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rgb-scale", type=float, default=0.0, help="RGB filters = this share of the old filters (0 = start exactly as the IR model)")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    model = YOLO(a.model)
    net = model.model
    conv = net.model[0].conv
    if conv.in_channels != 3:
        raise SystemExit("expected a 3-channel IR-only model")
    new = torch.nn.Conv2d(4, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = a.rgb_scale * conv.weight
        new.weight[:, 3:] = conv.weight.sum(dim=1, keepdim=True)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    net.model[0].conv = new
    net.yaml["ch"] = 4
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"{a.model} -> {out}: first layer {tuple(conv.weight.shape)} -> {tuple(new.weight.shape)}, RGB share {a.rgb_scale}")


if __name__ == "__main__":
    main()
