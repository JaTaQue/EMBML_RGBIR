"""Train a YOLO model on a data yaml and keep a record of the run.

    python tools/train.py --data-yaml <data yaml> --model weights/yolo26n_4ch.pt \\
        --name fusion_uavcb_s0 imgsz=640 epochs=30 batch=8 seed=0
    python tools/train.py --data-yaml <data yaml> --model weights/yolo26n.pt --name ir_uavcb_s0 --dry-run

This script knows nothing about splits, image kinds or datasets. The data yaml comes from
tools/convert_uavcb.py / tools/make_uavcb_variants.py (fusion/fusion.yaml, ir/ir.yaml, rgb/rgb.yaml, rgb_own/rgb_own.yaml
in the UAV-CB data folder) or from any other Ultralytics dataset. What it does:
  1. check that the data channels (`channels:` in the yaml, default 3) match the model input
  2. refuse a run name that already exists, so a result is never overwritten
  3. train with Ultralytics; every key=value after the options goes to it unchanged
  3b. --aug-channels adds brightness and contrast augmentation of RGB and IR (tools/augment_4ch.py)
  3c. --aug-rgb-drop blanks the RGB channels of 30% of the training pictures (tools/augment_4ch.py); not with 3b
  3d. --aug-rgb-shift moves the RGB channels of 80% of the training pictures by up to 6 px (tools/augment_4ch.py); not with 3b or 3c
  4. if a split_info.yaml sits next to the data yaml, copy it into the run folder, and write
     run_info.yaml (command, settings, code commit, host, Slurm job)

--dry-run does steps 1 and 2 and stops. Works the same on the laptop and on the HPC.
"""

import argparse
import datetime
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


def value(text):
    """'30' -> 30, '0.5' -> 0.5, 'True' -> True, 'None' -> None, '[1,2,3]' -> [1, 2, 3], anything else stays a string."""
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    if low == "none":
        return None
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    if text.startswith("[") and text.endswith("]"):  # a list such as freeze=[1,2,3]: Ultralytics only freezes real lists
        import ast

        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            pass
    return text


def parse_overrides(items):
    """['epochs=30', 'batch=8'] -> {'epochs': 30, 'batch': 8}; the Python API needs real types."""
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"extra argument must be key=value, got: {item}")
        k, v = item.split("=", 1)
        out[k] = value(v)
    return out


def git(*args):
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), *args],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_channels(data_yaml):
    with open(data_yaml) as f:
        return int(yaml.safe_load(f).get("channels", 3))


def model_channels(model_path):
    from ultralytics import YOLO

    return YOLO(model_path).model.model[0].conv.in_channels


def run_record(args, overrides):
    return "\n".join([
        f"name: {args.name}", f"data_yaml: {args.data_yaml}", f"model: {args.model}",
        "settings: " + (str({k: v for k, v in overrides.items() if k != "trainer"}) if overrides else "{}"),
        f"aug_channels: {args.aug_channels}", f"aug_rgb_drop: {args.aug_rgb_drop}", f"aug_rgb_shift: {args.aug_rgb_shift}", f"aug_combo: {args.aug_combo}", f"midfusion: {args.midfusion}",
        f"command: {' '.join(sys.argv)}", f"code_commit: {git('rev-parse', 'HEAD')}",
        f"host: {platform.node()}", f"slurm_job: {os.environ.get('SLURM_JOB_ID', 'none')}",
        f"started: {datetime.datetime.now().isoformat(timespec='seconds')}"]) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-yaml", required=True, help="Ultralytics data yaml (from convert_uavcb.py or any dataset)")
    p.add_argument("--model", required=True, help="weights file, e.g. weights/yolo26n.pt")
    p.add_argument("--name", required=True, help="run name; must not exist yet")
    p.add_argument("--project", default="runs", help="folder for the runs (default: runs)")
    p.add_argument("--aug-channels", action="store_true",
                   help="brightness and contrast augmentation of RGB and IR (4-channel data only, see tools/augment_4ch.py)")
    p.add_argument("--aug-rgb-drop", action="store_true",
                   help="blank the RGB channels of 30%% of the training pictures (4-channel data only, see tools/augment_4ch.py)")
    p.add_argument("--aug-rgb-shift", action="store_true",
                   help="move the RGB channels of 80%% of the training pictures by up to 6 px (4-channel data only, see tools/augment_4ch.py)")
    p.add_argument("--aug-combo", default="",
                   help='any mix of the 4-channel augmentations with a settable RGB shift, e.g. "shift=24,drop=0.3,channels=1" '
                        "(shift = max RGB shift in px, drop = chance the RGB is blanked, channels = brightness/contrast; see ComboTrainer in tools/augment_4ch.py)")
    p.add_argument("--midfusion", action="store_true",
                   help="train a mid-fusion model (tools/midfusion.py): --model must be a file made by tools/make_midfusion_init.py; takes the augmentations of --aug-combo")
    p.add_argument("--dry-run", action="store_true", help="check the channels and the run name, then stop")
    a, extra = p.parse_known_args()  # everything left over must be an Ultralytics key=value
    overrides = parse_overrides(extra)
    data_yaml = Path(a.data_yaml).expanduser().resolve()
    a.data_yaml = data_yaml

    have, need = (4 if a.midfusion else model_channels(a.model)), data_channels(data_yaml)   # a mid-fusion model takes 4 channels as a whole (its first conv takes 3, per path)
    if have != need:
        raise SystemExit(f"channels do not match: the model takes {have}, the data has {need} "
                         f"(`channels:` in {data_yaml.name}). Use a model with {need} input channels.")
    run_dir = Path(a.project).resolve() / a.name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists, pick a new name or delete it")
    print(f"data: {data_yaml}  channels: {need}  model: {a.model}")
    if a.dry_run:
        print("dry run: stopping before training")
        return

    from ultralytics import YOLO

    if a.aug_channels:
        if need != 4:
            raise SystemExit("--aug-channels needs 4-channel data (fusion)")
        from augment_4ch import ChannelTrainer

        overrides["trainer"] = ChannelTrainer  # a class: not written to the yaml, see run_record
    if a.aug_rgb_shift:
        if need != 4:
            raise SystemExit("--aug-rgb-shift needs 4-channel data (fusion)")
        if a.aug_channels or a.aug_rgb_drop:
            raise SystemExit("--aug-rgb-shift cannot be used with --aug-channels or --aug-rgb-drop (one trainer class)")
        from augment_4ch import RGBShiftTrainer

        overrides["trainer"] = RGBShiftTrainer
    if a.aug_rgb_drop:
        if need != 4:
            raise SystemExit("--aug-rgb-drop needs 4-channel data (fusion)")
        if a.aug_channels:
            raise SystemExit("--aug-rgb-drop and --aug-channels cannot be used together (one trainer class)")
        from augment_4ch import RGBDropTrainer

        overrides["trainer"] = RGBDropTrainer
    if a.midfusion and not a.aug_combo:
        a.aug_combo = "shift=0"
    if a.aug_combo:
        if need != 4:
            raise SystemExit("--aug-combo needs 4-channel data (fusion)")
        if a.aug_channels or a.aug_rgb_drop or a.aug_rgb_shift:
            raise SystemExit("--aug-combo replaces --aug-channels, --aug-rgb-drop and --aug-rgb-shift: use only one way")
        from augment_4ch import ComboTrainer

        combo = {"shift": 0, "drop": 0.0, "channels": 0}
        for part in a.aug_combo.split(","):
            k, v = part.split("=")
            if k.strip() not in combo:
                raise SystemExit(f"unknown --aug-combo key {k!r}; use shift, drop, channels")
            combo[k.strip()] = float(v)
        ComboTrainer.combo = combo
        overrides["trainer"] = ComboTrainer
        if a.midfusion:
            from midfusion import MidTrainer

            overrides["trainer"] = MidTrainer
        print("aug-combo:", combo)
    YOLO(a.model).train(data=str(data_yaml), project=str(Path(a.project).resolve()), name=a.name,
                        exist_ok=True, **overrides)
    info = data_yaml.parent / "split_info.yaml"
    if info.exists():
        shutil.copy(info, run_dir / "split_info.yaml")
    (run_dir / "run_info.yaml").write_text(run_record(a, overrides))
    print(f"record: {run_dir / 'run_info.yaml'}" + (" and split_info.yaml" if info.exists() else ""))


if __name__ == "__main__":
    main()
