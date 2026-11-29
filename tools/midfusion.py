"""Mid-level (feature) fusion for YOLO26: a second backbone for RGB, fused into the IR path at P3, P4 and P5.

    python tools/make_midfusion_init.py --ir runs/ir_uavcb_sgd_e60_s0/weights/best.pt --rgb runs/rgb_own_uavcb_e30_s0/weights/best.pt --out weights/midfusion_uavcb_s0.pt
    python tools/train.py --data-yaml <fusion.yaml> --model weights/midfusion_uavcb_s0.pt --midfusion --aug-combo "shift=24" --name ... optimizer=SGD lr0=0.01 epochs=60

Input: the 4-channel fusion pictures (R, G, B, IR), as for early fusion.
  IR path  : the IR channel repeated into 3 channels, through backbone layers 0-10, then the neck and the Detect head (the same model as IR-only).
  RGB path : channels R, G, B through its own copy of backbone layers 0-10 (an RGB-only backbone).
  Fusion   : after layers 4 (P3), 6 (P4) and 10 (P5) of the IR path, x = Conv1x1(concat(x_ir, x_rgb)), and the IR path goes on with x. The neck reads the fused
             maps. The 1x1 convolutions start as identity on the IR half and zero on the RGB half, so at the start the model gives EXACTLY the output of the IR model and
             training teaches it how much RGB to take in. The RGB path is not changed by the IR path (no cross connections), so the two streams stay independent until fused.
Cost: about the backbone of the model twice plus three 1x1 convolutions.
Pickled models are loaded with `from midfusion import MidFusionModel`, so tools/ must be on sys.path (it is for every tool in this folder).
"""
import copy

import torch
import torch.nn as nn
from ultralytics.nn.tasks import DetectionModel

from augment_4ch import ComboTrainer

FUSE_AT = (4, 6, 10)      # backbone layers whose output the neck reads (P3, P4, P5)
LAST_BACKBONE = 10


class MidFusionModel(DetectionModel):
    _ready = False       # False while the plain 3-channel model is being built (stride probe), so the normal forward is used

    def __init__(self, cfg="yolo26n.yaml", ch=4, nc=None, verbose=True):
        super().__init__(cfg, ch=3, nc=nc, verbose=False)
        # output channels at the fusion layers, from a probe through the backbone
        x, chans = torch.zeros(1, 3, 64, 64), {}
        self.model.eval()
        with torch.no_grad():
            for m in self.model[:LAST_BACKBONE + 1]:
                x = m(x)
                if m.i in FUSE_AT:
                    chans[m.i] = x.shape[1]
        self.model.train()
        self.rgb_stream = nn.ModuleList(copy.deepcopy(list(self.model[:LAST_BACKBONE + 1])))
        self.fuse_convs = nn.ModuleDict()
        for i, c in chans.items():
            conv = nn.Conv2d(2 * c, c, 1, bias=True)
            with torch.no_grad():
                conv.weight.zero_(); conv.bias.zero_()
                conv.weight[:, :c, 0, 0] = torch.eye(c)      # identity on the IR half, zero on the RGB half
            self.fuse_convs[str(i)] = conv
        self.yaml["channels"] = 4
        self._ready = True
        if verbose:
            self.info()

    def _predict_once(self, x, profile=False, embed=None):
        if not self._ready or x.shape[1] == 3:
            return super()._predict_once(x, profile, embed)
        rgb, ir = x[:, :3], x[:, 3:4].repeat(1, 3, 1, 1)
        feats, r = {}, rgb
        for m in self.rgb_stream:
            r = m(r)
            if m.i in FUSE_AT:
                feats[m.i] = r
        y, x = [], ir
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if m.i in FUSE_AT:
                x = self.fuse_convs[str(m.i)](torch.cat([x, feats[m.i]], 1))
            y.append(x if m.i in self.save else None)
        return x


class MidTrainer(ComboTrainer):
    """ComboTrainer (shift / RGB drop / brightness augmentation of the 4-channel batch) that builds a MidFusionModel."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = MidFusionModel(cfg, ch=4, nc=self.data["nc"], verbose=verbose)
        if weights:
            model.load(weights)
        return model
