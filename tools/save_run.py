"""Save a finished UAV-CB run into the repo: one row in results/runs.csv, the small record files, and (for important runs) the model.

    python tools/save_run.py runs/<name> [--note "why this run, what it showed"]
    python tools/save_run.py runs/<name> --model [--weights best|last]

Reads the files the run folder already has (args.yaml, run_info.yaml, results.csv) and
  - copies run_info.yaml and results.csv into results/<name>/
  - adds one row to results/runs.csv: the variant (fusion, ir, rgb, rgb_own, from the data yaml), the settings and the VAL metrics of the last epoch
  - with --model, also copies the weights to models/<name>_<best|last>.pt and writes the path into the row
TEST numbers are not in this table: run tools/eval_coco.py --csv results/test_metrics.csv on the saved runs.
A row is added once and never edited: if a number was wrong, make a new run. The val numbers are the Ultralytics ones (mAP50-95 = COCO AP over
IoU 0.5 to 0.95) from the last epoch, for the one class `drone`.
"""
import argparse
import csv
import datetime
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["run", "date", "variant", "model", "epochs", "batch", "imgsz", "optimizer", "lr0", "seed", "aug_combo",
           "val_precision", "val_recall", "val_mAP50", "val_mAP50-95", "model_file", "note"]


def load_yaml(path):
    p = Path(path)
    return (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}


def last_metrics(path):
    with open(path, newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        raise SystemExit(f"{path} has no epochs")
    return len(rows), rows[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--note", default="")
    ap.add_argument("--model", action="store_true", help="also copy the weights into models/")
    ap.add_argument("--weights", default="best", choices=["best", "last"])
    a = ap.parse_args()
    run = Path(a.run_dir).resolve()
    name = run.name
    args, info = load_yaml(run / "args.yaml"), load_yaml(run / "run_info.yaml")
    if not (run / "results.csv").exists():
        raise SystemExit(f"{run}/results.csv is missing: not a finished run")
    table = ROOT / "results" / "runs.csv"
    if table.exists() and name in {r["run"] for r in csv.DictReader(open(table))}:
        raise SystemExit(f"{name} is already in {table}: a row is never edited, make a new run")
    epochs, m = last_metrics(run / "results.csv")
    data = str(args.get("data", ""))
    variant = Path(data).parent.name if data else "NA"
    combo = str(info.get("aug_combo", "") or "")
    model_file = ""
    if a.model:
        src = run / "weights" / f"{a.weights}.pt"
        if not src.exists():
            raise SystemExit(f"{src} is missing")
        dst = ROOT / "models" / f"{name}_{a.weights}.pt"
        dst.parent.mkdir(exist_ok=True)
        if dst.exists():
            raise SystemExit(f"{dst} exists: a model is never replaced")
        shutil.copy(src, dst)
        model_file = f"models/{dst.name}"
    rec = ROOT / "results" / name
    rec.mkdir(parents=True, exist_ok=True)
    for f in ("run_info.yaml", "results.csv"):
        if (run / f).exists():
            shutil.copy(run / f, rec / f)
    row = [name, datetime.date.fromtimestamp((run / "results.csv").stat().st_mtime).isoformat(), variant, Path(str(args.get("model", ""))).name, epochs,
           args.get("batch", ""), args.get("imgsz", ""), args.get("optimizer", ""), args.get("lr0", ""), args.get("seed", ""), combo,
           m.get("metrics/precision(B)", ""), m.get("metrics/recall(B)", ""), m.get("metrics/mAP50(B)", ""), m.get("metrics/mAP50-95(B)", ""), model_file, a.note]
    new = not table.exists()
    table.parent.mkdir(exist_ok=True)
    with open(table, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(COLUMNS)
        w.writerow(row)
    print(f"saved {name}: {variant}, {epochs} epochs, val AP {m.get('metrics/mAP50-95(B)', '')}" + (f", model {model_file}" if model_file else ""))


if __name__ == "__main__":
    main()
