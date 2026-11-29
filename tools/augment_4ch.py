"""Brightness and contrast augmentation for the 4-channel fusion input (R, G, B, IR).

Used by `tools/train.py --aug-channels`. Ultralytics HSV augmentation is made for 3-channel colour
pictures (our runs switch it off), so this does the same job per modality:

  for each training picture, with probability P (0.8), independently for RGB (channels 0-2, one
  setting for all three) and for IR (channel 3):
      x' = clip(gain * (x - mean) + mean + shift, 0, 1)
  gain is drawn from [GAIN_LOW, GAIN_HIGH], shift from [-SHIFT, SHIFT] (pictures are in 0..1 here).

It runs on the GPU after mosaic, scale and flips (on the batch, in `preprocess_batch`), only in
training: the validation step does not call it. RGB and IR get different random numbers, because the
two cameras change brightness for different reasons (light for RGB, temperature and camera auto-gain
for IR). The range is mild on purpose: a much lower contrast would make a 6 px drone invisible.
"""

import torch
from ultralytics.models.yolo.detect import DetectionTrainer

P = 0.8
GAIN_LOW, GAIN_HIGH = 0.7, 1.3
SHIFT = 20 / 255


def adjust(img, p=P, gain=(GAIN_LOW, GAIN_HIGH), shift=SHIFT):
    """img: (B, 4, H, W) float in 0..1. Returns a new tensor of the same shape."""
    b = img.shape[0]
    out = img.clone()
    for ch in (slice(0, 3), slice(3, 4)):  # RGB, IR
        x = out[:, ch]
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        g = torch.empty(b, 1, 1, 1, device=img.device).uniform_(*gain)
        s = torch.empty(b, 1, 1, 1, device=img.device).uniform_(-shift, shift)
        on = (torch.rand(b, 1, 1, 1, device=img.device) < p).float()
        g = on * g + (1 - on)  # off: gain 1, shift 0
        s = on * s
        out[:, ch] = ((x - mean) * g + mean + s).clamp_(0, 1)
    return out


class ChannelTrainer(DetectionTrainer):
    """DetectionTrainer with brightness and contrast augmentation of RGB and IR."""

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if batch["img"].shape[1] != 4:
            raise SystemExit("--aug-channels needs 4-channel data (fusion)")
        batch["img"] = adjust(batch["img"])
        return batch


RGB_DROP = 0.3
GREY = 114 / 255  # the value Ultralytics pads with


def rgb_drop(img, p=RGB_DROP):
    """img: (B, 4, H, W). With probability p per picture, replace the RGB channels (0-2) with grey, so the
    model has to find the drone from IR alone and cannot rely on RGB being there. Returns a new tensor."""
    out = img.clone()
    off = torch.rand(img.shape[0], device=img.device) < p
    out[off, :3] = GREY
    return out


class RGBDropTrainer(DetectionTrainer):
    """DetectionTrainer that blanks the RGB channels of a share of the training pictures (`--aug-rgb-drop`).

    Why: in the cv1 runs the model hardly used RGB for drones (RGB shifted by 8 px: no change; RGB removed: small
    drop; IR removed: recall 0). This tests whether forcing a model to cope without RGB changes anything.
    Note the opposite risk: it teaches the model to rely on IR even more."""

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if batch["img"].shape[1] != 4:
            raise SystemExit("--aug-rgb-drop needs 4-channel data (fusion)")
        batch["img"] = rgb_drop(batch["img"])
        return batch


RGB_SHIFT = 6   # pixels, plus or minus, on the 640 x 640 training picture
SHIFT_P = 0.8


def rgb_shift(img, max_shift=RGB_SHIFT, p=SHIFT_P):
    """img: (B, 4, H, W). With probability p per picture, move the RGB channels (0-2) by a random whole number of pixels
    in x and y (each from -max_shift to +max_shift), IR (channel 3) stays. The picture edge is filled by repeating its border.
    Why: in UAV-CB the RGB and IR pictures of one drone are a median 8 px apart (3 to 4 px in RGBT-Tiny) and the gap changes from frame
    to frame, but the labels follow the IR picture. This teaches the model that RGB is only roughly aligned. Returns a new tensor."""
    b, _, h, w = img.shape
    out = img.clone()
    pad = torch.nn.functional.pad(img[:, :3], (max_shift,) * 4, mode="replicate")
    for i in range(b):
        if torch.rand(1).item() < p:
            dx = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
            dy = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
            out[i, :3] = pad[i, :, max_shift + dy:max_shift + dy + h, max_shift + dx:max_shift + dx + w]
    return out


class RGBShiftTrainer(DetectionTrainer):
    """DetectionTrainer that moves the RGB channels of the training pictures by a random shift (`--aug-rgb-shift`)."""

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if batch["img"].shape[1] != 4:
            raise SystemExit("--aug-rgb-shift needs 4-channel data (fusion)")
        batch["img"] = rgb_shift(batch["img"])
        return batch


class ComboTrainer(DetectionTrainer):
    """DetectionTrainer with any mix of the three augmentations above and a settable RGB shift (`--aug-combo`).

    The settings come in a dict (set by tools/train.py from  --aug-combo "shift=24,drop=0.3,channels=1"):
      shift    max RGB shift in px, plus or minus, in x and y (0 = off; the single flag --aug-rgb-shift is fixed at 6)
      drop     probability that the RGB channels of a picture are replaced by grey (0 = off)
      channels 1 = brightness and contrast augmentation of RGB and IR
    Order: shift, then drop, then channels. Needs 4-channel data."""

    combo = {"shift": 0, "drop": 0.0, "channels": 0}

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if batch["img"].shape[1] != 4:
            raise SystemExit("--aug-combo needs 4-channel data (fusion)")
        img = batch["img"]
        c = type(self).combo
        if c["shift"] > 0:
            img = rgb_shift(img, max_shift=int(c["shift"]))
        if c["drop"] > 0:
            img = rgb_drop(img, p=float(c["drop"]))
        if c["channels"]:
            img = adjust(img)
        batch["img"] = img
        return batch
