#!/usr/bin/env python3
"""Verify corrected retinal segmentation outputs and collect a fresh report bundle.

Run from RETINAL_VESSEL_SEGMENTATION_GDIAS:
    python collect_report_assets.py --check-only
    python collect_report_assets.py
No training, result overwriting or deletion. Standard-library checks work without
extra packages; Pillow/NumPy and Matplotlib enable additional verification/plots.
"""
import argparse
import base64
import csv
import json
import math
import os
import shutil
import statistics
import struct
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=Path.cwd())
parser.add_argument("--check-only", action="store_true")
args = parser.parse_args()
root = args.project.expanduser().resolve()
os.chdir(root)

METHODS = ["Frangi", "Black-hat", "Otsu", "U-Net"]
CLASSICAL = {"Frangi": "frangi", "Black-hat": "blackhat", "Otsu": "otsu"}
METRICS = ["Dice", "IoU", "Sensitivity", "Specificity", "Accuracy"]
ids_train = {str(i) for i in range(21, 41)}
ids_test = {f"{i:02d}" for i in range(1, 21)}
ids_chase = {f"{i:02d}" for i in range(1, 9)}
P1, P2, P3 = (Path(f"results/partie_{n}") for n in range(1, 4))
CHASE = P3 / "CHASE_DB1"
notes, errors, warnings = [], [], []
tables, figures, masks = {}, [], []


def report(ok, message, detail=""):
    line = f"[{'OK' if ok else 'FAIL'}] {message}" + (f" — {detail}" if detail else "")
    print(line)
    notes.append(line)
    if not ok:
        errors.append(message)
    return ok


def warn(message):
    line = "[WARNING] " + message
    warnings.append(message)
    notes.append(line)
    print(line)


def load(path, required_rows=None):
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        report(bool(rows) and (required_rows is None or len(rows) == required_rows),
               str(path), f"{len(rows)} rows" + (f", expected {required_rows}" if required_rows else ""))
        tables[path] = rows
        return rows
    except (OSError, UnicodeError, csv.Error) as e:
        report(False, str(path), str(e))
        return []


def same_keys(rows, ids, methods, label):
    try:
        expected = {(i, m) for i in ids for m in methods}
        actual = [(r["Image"], r["Méthode"]) for r in rows]
        report(len(set(actual)) == len(actual) and set(actual) == expected, label,
               f"{len(actual)} image/method pairs")
    except KeyError as e:
        report(False, label, f"Missing column {e}")


def from_counts(tp, tn, fp, fn):
    def ratio(a, b):
        return a / b if b else float("nan")
    return dict(zip(METRICS, [ratio(2*tp, 2*tp+fp+fn), ratio(tp, tp+fp+fn),
                             ratio(tp, tp+fn), ratio(tn, tn+fp),
                             ratio(tp+tn, tp+tn+fp+fn)]))


def check_metrics(rows, label, counts=True):
    try:
        good = bool(rows)
        for r in rows:
            if counts:
                tp, tn, fp, fn = [int(r[k]) for k in ("TP", "TN", "FP", "FN")]
                exp = from_counts(tp, tn, fp, fn)
                good &= min(tp, tn, fp, fn) >= 0 and tp+tn+fp+fn > 0
            for m in METRICS:
                v = float(r[m])
                good &= math.isfinite(v) and 0 <= v <= 1
                if counts:
                    good &= math.isclose(v, exp[m], rel_tol=1e-7, abs_tol=1e-9)
        report(good, label, "metric ranges and confusion counts" if counts else "metric ranges")
    except (KeyError, ValueError, TypeError) as e:
        report(False, label, str(e))


def check_file(path, label=None):
    return report(path.is_file() and path.stat().st_size > 0, label or str(path))


def check_pngs(paths, label):
    bad = []
    for path in paths:
        try:
            with path.open("rb") as f:
                head = f.read(24)
            if len(head) != 24 or not head.startswith(b"\x89PNG\r\n\x1a\n") or head[12:16] != b"IHDR":
                raise ValueError("Not a PNG")
            w, h = struct.unpack(">II", head[16:24])
            if min(w, h) <= 0:
                raise ValueError("Invalid size")
        except (OSError, ValueError, struct.error):
            bad.append(str(path))
    report(not bad and bool(paths), label, f"{len(paths)-len(bad)}/{len(paths)} readable PNG headers"
           + (f"; examples missing/corrupt: {bad[:3]}" if bad else ""))


# Read only those outputs produced by the corrected notebooks.
classic = load(P1 / "classical_metrics_per_image.csv", 60)
vascular20 = load(P1 / "vascular_measurements_per_image.csv", 80)
split = load(P2 / "drive_split.csv", 20)
history = load(P2 / "training_history.csv", 30)
pred_index = load(P2 / "drive_test_predictions.csv", 20)
summary_model = load(P2 / "project_summary.csv", 1)
compare = load(P3 / "comparison_per_image.csv", 16)
drive_summary = load(P3 / "drive_validation_summary.csv", 4)
unet_val = load(P3 / "unet_validation_per_image.csv", 4)
thin = load(P3 / "thin_vessel_analysis.csv", 16)
vascular4 = load(P3 / "vascular_measurements_summary.csv", 20)
vascular_errors = load(P3 / "vascular_measurement_errors.csv", 16)
chase = load(CHASE / "chase_test_metrics_per_image.csv", 32)
chase_global = load(CHASE / "chase_test_metrics_global.csv", 4)
macro = load(P3 / "dataset_comparison_macro.csv", 8)
all_rows = load(P3 / "rapport_recapitulatif_partie_3.csv", 48)
load(P3 / "guide_interpretation.csv", 7)
if (P3 / "inter_observer_metrics.csv").exists():
    warn("inter_observer_metrics.csv exists but the uploaded run did not evaluate a second observer; not exported.")
else:
    warn("Second observer not evaluated (expected for this run).")
if (P2 / "drive_test_metrics_per_image.csv").exists():
    warn("Ignoring old DRIVE-Test metrics: the uploaded run has no annotated DRIVE-Test images.")

try:
    train_ids = {r["Image"] for r in split if r["Split"] == "train"}
    val_ids = {r["Image"] for r in split if r["Split"] == "validation"}
    report(len(train_ids)==16 and len(val_ids)==4 and not train_ids & val_ids and
           train_ids | val_ids == ids_train, "DRIVE split: 16 train, 4 validation; no overlap",
           str(sorted(val_ids)))
except KeyError as e:
    report(False, "DRIVE split", str(e))
    val_ids = set()
same_keys(classic, ids_train, CLASSICAL, "Classical evaluation coverage")
same_keys(vascular20, ids_train, [*CLASSICAL, "Ground Truth"], "Classical vascular coverage")
same_keys(compare, val_ids, METHODS, "DRIVE validation coverage")
same_keys(unet_val, val_ids, ["U-Net"], "U-Net validation coverage")
same_keys(thin, val_ids, METHODS, "Thin-vessel coverage")
same_keys(vascular4, val_ids, [*METHODS, "Ground Truth"], "Validation vascular coverage")
same_keys(vascular_errors, val_ids, METHODS, "Vascular measurement-error coverage")
same_keys(chase, ids_chase, METHODS, "CHASE coverage")
for rows, name in [(classic,"Classical metrics"),(compare,"DRIVE metrics"),
                   (chase,"CHASE metrics"),(chase_global,"CHASE micro metrics"),
                   (unet_val,"U-Net metrics"),(all_rows,"Combined metrics")]:
    check_metrics(rows, name)
for rows, name in [(macro,"Dataset macro averages"),(drive_summary,"DRIVE macro averages")]:
    check_metrics(rows, name, counts=False)

try:
    pair_index = {(r["image_id"], r["prediction_file"]) for r in pred_index}
    report(pair_index == {(i,f"{i}_prediction.png") for i in ids_test} and
           all(r["GT_disponible"].lower()=="false" for r in pred_index),
           "20 DRIVE-Test predictions; no fake annotations")
    best = max(history, key=lambda r: float(r["val_Dice"]))
    report(sorted(int(r["epoch"]) for r in history)==list(range(1,31)) and
           math.isclose(float(best["val_Dice"]), float(summary_model[0]["Best_validation_Dice"]),
                        rel_tol=1e-7) and int(best["epoch"])==int(summary_model[0]["Best_epoch"]),
           "Training history and best epoch agree",
           f"epoch {best['epoch']}, Dice {float(best['val_Dice']):.2%}")
except (KeyError, ValueError, IndexError) as e:
    report(False, "Prediction index / training history", str(e))
check_file(Path("models/unet_best.pth"), "Best model checkpoint exists (not loaded)")
try:
    macro_ok = len(macro)==8
    for dataset, rows in [("DRIVE", compare), ("CHASE_DB1", chase)]:
        for method in METHODS:
            src = [r for r in rows if r["Méthode"]==method]
            out = [r for r in macro if r["Dataset"]==dataset and r["Méthode"]==method]
            macro_ok &= len(out)==1 and bool(src)
            if src and len(out)==1:
                macro_ok &= int(out[0]["Nombre_images"])==len(src)
                macro_ok &= all(math.isclose(float(out[0][m]),statistics.mean(float(r[m]) for r in src),
                                               rel_tol=1e-7, abs_tol=1e-9) for m in METRICS)
    report(macro_ok, "Macro summary matches per-image scores")
except (KeyError, ValueError, IndexError) as e:
    report(False, "Macro summary", str(e))

classical_predictions = [P1/f"{i}_training_{m}.png" for i in sorted(ids_train) for m in CLASSICAL.values()]
classical_skeletons = [p.with_name(p.stem+"_skeleton.png") for p in classical_predictions]
drive_preds = [P2/"predictions"/f"{i}_prediction.png" for i in sorted(ids_test)]
chase_preds = [CHASE/"predictions"/f"{i}_{m}.png" for i in sorted(ids_chase) for m in METHODS]
for files, destination in [(classical_predictions, "DRIVE_classical"),
                           (classical_skeletons, "DRIVE_skeletons"),
                           (drive_preds,"DRIVE_test_UNet"),
                           (chase_preds,"CHASE_test_all_methods")]:
    check_pngs(files, destination)
    masks.extend((p, destination) for p in files)
for fig in ["comparison_drive_validation.png","error_overlay.png"]:
    check_file(P3/fig)
    figures.append((P3/fig,fig))

# Extract the figures displayed inside the notebook, including plots not saved
# to results/. Cell numbering matches the uploaded corrected notebooks.
figure_cells = {
    1: {8:"01_image_originale",9:"02_canal_vert",10:"03_CLAHE",
        11:"04_filtre_gaussien",12:"05_Frangi",13:"06_Blackhat",
        14:"07_Otsu",15:"08_FOV_erosion",19:"09_squelette_bifurcations"},
    2: {7:"10_image_GT_FOV",9:"11_pretraitement_UNet",
        17:"12_courbes_entrainement",22:"13_predictions_UNet_DRIVE_test"},
}
embedded = []
for part, expected in [(1,20),(2,23),(3,21)]:
    choices = sorted(root.glob(f"Partie {part:02d}*.ipynb"), key=lambda p:p.stat().st_mtime, reverse=True)
    if not choices:
        choices = sorted(root.glob(f"Partie_{part:02d}*.ipynb"), key=lambda p:p.stat().st_mtime, reverse=True)
    if not choices:
        report(False, f"Notebook Partie {part:02d} not found")
        continue
    nb_path = choices[0]
    if len(choices)>1:
        warn(f"Several Partie {part:02d} notebooks; using most recently modified: {nb_path.name}")
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb["cells"]
        code_cells = [c for c in cells if c["cell_type"]=="code"]
        nb_errors = [o.get("evalue","") for c in code_cells for o in c.get("outputs",[])
                     if o.get("output_type")=="error"]
        report(len(cells)==expected and all(c.get("execution_count") is not None for c in code_cells)
               and not nb_errors, f"Notebook Partie {part:02d} saved and executed",
               f"{nb_path.name}; {len(cells)} cells, {len(nb_errors)} exceptions")
        for number, title in figure_cells.get(part,{}).items():
            outputs = [o["data"]["image/png"] for o in cells[number-1].get("outputs",[])
                       if "image/png" in o.get("data",{})]
            report(bool(outputs), f"Saved figure cell {part:02d}/{number}")
            for j, data in enumerate(outputs,1):
                raw = base64.b64decode("".join(data) if isinstance(data,list) else data)
                embedded.append((f"{title}" + (f"_{j}" if len(outputs)>1 else "")+".png", raw))
    except (OSError, ValueError, KeyError, IndexError) as e:
        report(False, f"Notebook Partie {part:02d}", str(e))

# Verify masks at pixel level with the same FOV and annotation reading as the notebooks.
try:
    import numpy as np
    from PIL import Image
except ImportError:
    warn("Pillow/NumPy absent from terminal Python. Skipped pixel-level checks; use Jupyter's Python environment.")
else:
    def binary(path, png=False):
        with Image.open(path) as im:
            if png:
                arr=np.array(im.convert("L"))
                if not np.isin(arr,[0,255]).all():
                    raise ValueError(f"Non-binary prediction: {path}")
                return arr>0
            return np.array(im.convert("L"))>0

    def verify_mask(pred_path, fov_path, gt_path=None, row=None):
        p, f=binary(pred_path,True),binary(fov_path)
        if p.shape != f.shape or np.any(p & ~f) or not f.any():
            raise ValueError(f"Shape/FOV mismatch: {pred_path}")
        if gt_path is not None:
            g=binary(gt_path)
            if g.shape != f.shape:
                raise ValueError(f"GT/FOV mismatch: {gt_path}")
            a,b=p[f],g[f]
            counts=[int((a&b).sum()),int((~a&~b).sum()),int((a&~b).sum()),int((~a&b).sum())]
            if row is not None and counts != [int(row[k]) for k in ("TP","TN","FP","FN")]:
                raise ValueError(f"Saved prediction does not match CSV: {pred_path}")

    try:
        for r in classic:
            i, method=r["Image"],r["Méthode"]
            base=Path("data/DRIVE-Training")
            verify_mask(P1/f"{i}_training_{CLASSICAL[method]}.png",
                        base/"Mask"/f"{i}_training_mask.gif",
                        base/"1st_manual"/f"{i}_manual1.gif", r)
        for i in sorted(ids_test):
            verify_mask(P2/"predictions"/f"{i}_prediction.png",
                        Path("data/DRIVE-Test/mask")/f"{i}_test_mask.gif")
        report(True,"DRIVE saved masks: binary, native shape, within FOV; classical CSV counts reproduced")
    except (OSError, ValueError, KeyError) as e:
        report(False,"DRIVE pixel-level verification",str(e))

    def subdir(parent,name):
        return next((p for p in parent.iterdir() if p.is_dir() and p.name.lower()==name),None)

    custom=os.getenv("CHASE_TEST_DIR")
    possible=[]
    if custom:
        possible=[Path(custom).expanduser()]
    else:
        for p in Path("data").rglob("*"):
            parts=[x.lower() for x in p.parts]
            if p.is_dir() and p.name.lower()=="images" and "test" in parts and any("chase" in x for x in parts):
                d=p.parent
                if subdir(d,"1st_manual") and subdir(d,"mask"):
                    possible.append(d)
    if len(possible)==1 and possible[0].is_dir():
        chase_source=possible[0]
        try:
            fov_dir,gt_dir=subdir(chase_source,"mask"),subdir(chase_source,"1st_manual")
            if not fov_dir or not gt_dir:
                raise FileNotFoundError("CHASE mask/1st_manual missing")
            for r in chase:
                i,m=r["Image"],r["Méthode"]
                verify_mask(CHASE/"predictions"/f"{i}_{m}.png",
                            fov_dir/f"{i}_test.tif",gt_dir/f"{i}_manual1.tif",r)
            report(True,"CHASE saved masks: all 32 predictions reproduce CSV confusion counts within FOV")
        except (OSError,ValueError,KeyError) as e:
            report(False,"CHASE pixel-level verification",str(e))
    else:
        chase_source=None
        warn("CHASE source folder not uniquely located; set CHASE_TEST_DIR as for notebook 3 to verify pixel counts.")

if errors:
    print(f"\n{len(errors)} checks failed. Fix these before exporting a report bundle.")
    sys.exit(1)
print(f"\nVerification passed ({len(warnings)} warning(s)).")
if args.check_only:
    sys.exit(0)

# New subdirectory avoids mixing with older report_assets.
out=Path("report_assets")/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
for name in ("tables","figures","annexes"):
    (out/name).mkdir(parents=True,exist_ok=False)
for path in tables:
    shutil.copy2(path,out/"tables"/path.name)
for path,name in figures:
    shutil.copy2(path,out/"figures"/name)
for name,raw in embedded:
    (out/"figures"/name).write_bytes(raw)
for path,destination in masks:
    folder=out/"annexes"/destination
    folder.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,folder/path.name)

# Add ready-to-use mean tables straight from the freshly verified CSV files.
def mean_table(rows,columns,filename):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["Méthode"]].append(r)
    with (out/"tables"/filename).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["Méthode","Nombre_images",*columns])
        writer.writeheader()
        for m,items in sorted(grouped.items()):
            writer.writerow({"Méthode":m,"Nombre_images":len(items),**{
                c:statistics.mean(float(r[c]) for r in items) for c in columns}})

vascular_cols=["Vascular_density","Mean_diameter_pixels_approx","Bifurcation_candidates"]
mean_table(classic,METRICS,"classical_20_mean.csv")
mean_table(vascular20,vascular_cols,"vascular_20_mean.csv")
mean_table(vascular4,vascular_cols,"vascular_validation_mean.csv")
mean_table(vascular_errors,[c+"_absolute_error" for c in vascular_cols],"vascular_validation_MAE.csv")
mean_table(thin,["Thin_centerline_recall"],"thin_vessel_DRIVE_mean.csv")
mean_table(chase,["Thin_centerline_recall"],"thin_vessel_CHASE_mean.csv")

# Include original image, mask, and ground truth for the representative DRIVE image.
for src, name in [
    (Path("data/DRIVE-Training/Images/21_training.tif"),"DRIVE_21_original.tif"),
    (Path("data/DRIVE-Training/1st_manual/21_manual1.gif"),"DRIVE_21_ground_truth.gif"),
    (Path("data/DRIVE-Training/Mask/21_training_mask.gif"),"DRIVE_21_FOV.gif"),
    (Path("data/DRIVE-Test/Images/01_test.tif"),"DRIVE_test_01_original.tif")]:
    if src.is_file():
        shutil.copy2(src,out/"figures"/name)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    warn("Matplotlib not available; existing notebook figures and tables were still collected.")
else:
    fig, ax=plt.subplots(figsize=(9,5))
    x=list(range(len(METHODS)))
    for j,(dataset,label,color) in enumerate([("DRIVE","DRIVE validation (n=4)","#377eb8"),
                                           ("CHASE_DB1","CHASE test (n=8)","#e7a13b")]):
        scores=[next(float(r["Dice"]) for r in macro if r["Dataset"]==dataset and r["Méthode"]==m)
                for m in METHODS]
        bars=ax.bar([i+(j-.5)*.35 for i in x],scores,.35,label=label,color=color)
        ax.bar_label(bars,labels=[f"{s:.1%}" for s in scores],padding=3,fontsize=9)
    ax.set_xticks(x,METHODS)
    ax.set_ylim(0,1.06)
    ax.set_ylabel("Dice moyen (macro)")
    ax.set_title("Comparaison et généralisation des méthodes")
    ax.legend(loc="upper right")
    ax.grid(axis="y",alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"figures"/"14_comparaison_DRIVE_CHASE.png",dpi=220)
    plt.close(fig)

    # Optional source-image comparison for the fixed CHASE example 01.
    try:
        if 'chase_source' in globals() and chase_source:
            from PIL import Image
            example_id="01"
            image_dir=subdir(chase_source,"images")
            gt_dir=subdir(chase_source,"1st_manual")
            paths=[image_dir/f"{example_id}_test.tif",gt_dir/f"{example_id}_manual1.tif"]+[
                CHASE/"predictions"/f"{example_id}_{m}.png" for m in METHODS]
            fig,axes=plt.subplots(2,3,figsize=(13,8))
            for ax,path,title in zip(axes.ravel(),paths,["Image originale","Annotation manuelle",*METHODS]):
                with Image.open(path) as im:
                    ax.imshow(im.convert("RGB") if title=="Image originale" else im.convert("L"),
                              cmap=None if title=="Image originale" else "gray")
                ax.set_title(title)
                ax.axis("off")
            fig.suptitle("CHASE_DB1 — exemple fixé : image 01")
            fig.tight_layout()
            fig.savefig(out/"figures"/"15_CHASE_01_comparaison.png",dpi=220)
            plt.close(fig)
    except (OSError,NameError,ImportError) as e:
        warn(f"Optional CHASE panel not generated: {e}")

(out/"verification.txt").write_text("\n".join(notes)+"\n",encoding="utf-8")
(out/"README.txt").write_text(
    "Figures et tableaux de l'exécution corrigée.\n"
    "DRIVE-Training: 20 images pour les classiques (descriptif).\n"
    "DRIVE validation: 4 images, 16 pour entraînement U-Net.\n"
    "DRIVE-Test: 20 prédictions sans annotations, pas de Dice test.\n"
    "CHASE_DB1: 8 images externes, mêmes paramètres, sans réentraînement.\n"
    "Comparer les moyennes MACRO dans dataset_comparison_macro.csv.\n"
    "Le fichier chase_test_metrics_global.csv contient les moyennes MICRO.\n"
    "L'épaisseur est approximative, en pixels ; bifurcations candidates.\n"
    "Les annexes contiennent les 172 masques/squelettes PNG.\n"
    "Aucun ancien résultat *_21.csv ou *_prediction.png de CHASE n'a été repris.\n"
    "Voir verification.txt pour les vérifications et limitations.\n",encoding="utf-8")
print(f"\nAssets saved: {out.resolve()}")
print(f"Tables: {len(list((out/'tables').iterdir()))}, figures: {len(list((out/'figures').iterdir()))}, annexes: {len(masks)}")
print("To archive: tar -czf report_assets.tar.gz -C report_assets", out.name)
