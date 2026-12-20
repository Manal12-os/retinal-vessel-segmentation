from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.filters import frangi, threshold_otsu
from skimage.morphology import skeletonize, remove_small_objects
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn as nn

ROOT = Path.home() / "RETINAL_VESSEL_SEGMENTATION_GDIAS"
TRAIN_DIR = ROOT / "data" / "data" / "DRIVE-Training"
MODEL_PATH = ROOT / "models" / "unet_best.pth"
OUT_DIR = ROOT / "report_assets" / "section10_fixes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# 1. Load DRIVE image 21, Ground Truth, and FOV mask
# ---------------------------------------------------------
img_path = next(ROOT.rglob("21_training.tif"), None)
gt_path = next(ROOT.rglob("21_manual1.gif"), None)
fov_path = next(ROOT.rglob("21_training_mask.gif"), None)
if not all([img_path, gt_path, fov_path]):
    raise FileNotFoundError(f"Missing files -> img:{img_path}, gt:{gt_path}, fov:{fov_path}")
img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) > 127
fov = cv2.imread(str(fov_path), cv2.IMREAD_GRAYSCALE) > 127

green = img_bgr[:, :, 1]
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
green_clahe = clahe.apply(green)
green_denoised = cv2.GaussianBlur(green_clahe, (3, 3), 0)

def compute_metrics(pred, gt_mask, valid_fov):
    p = pred.astype(bool) & valid_fov
    g = gt_mask.astype(bool) & valid_fov
    tp = int(np.sum(p & g))
    tn = int(np.sum((~p) & (~g) & valid_fov))
    fp = int(np.sum(p & (~g) & valid_fov))
    fn = int(np.sum((~p) & g))
    eps = 1e-8
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Dice": (2 * tp) / (2 * tp + fp + fn + eps),
        "IoU": tp / (tp + fp + fn + eps),
        "Sensitivity": tp / (tp + fn + eps),
        "Specificity": tn / (tn + fp + eps),
        "Accuracy": (tp + tn) / (tp + tn + fp + fn + eps),
    }

# ---------------------------------------------------------
# FIX 1: Erode the FOV mask to eliminate the outer border ring
# ---------------------------------------------------------
kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
fov_eroded = cv2.erode(fov.astype(np.uint8), kernel_erode, iterations=1) > 0

# Re-run multi-scale Frangi (sigmas 1..4) with black_ridges=True
frangi_resp = frangi(green_denoised.astype(np.float32) / 255.0, sigmas=range(1, 5), black_ridges=True)
frangi_resp = np.nan_to_num(frangi_resp)
frangi_norm = (frangi_resp / (frangi_resp.max() + 1e-8) * 255).astype(np.uint8)
frangi_raw_bin = frangi_norm > threshold_otsu(frangi_norm)

# Compare BEFORE (no erosion) vs AFTER (eroded FOV + remove_small_objects)
frangi_before = remove_small_objects(frangi_raw_bin, max_size=19) & fov
frangi_after = remove_small_objects(frangi_raw_bin, max_size=19) & fov_eroded

m_before = compute_metrics(frangi_before, gt, fov)
m_after = compute_metrics(frangi_after, gt, fov_eroded)

# Also compute Black-hat on eroded FOV
bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
blackhat = cv2.morphologyEx(green_denoised, cv2.MORPH_BLACKHAT, bh_kernel)
_, bh_bin = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
bh_bin = bh_bin > 0
m_bh = compute_metrics(bh_bin, gt, fov_eroded)

# Save side-by-side comparison figure for Frangi border fix
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(frangi_before, cmap="gray")
axes[0].set_title(f"Frangi AVANT érosion FOV\nDice: {m_before['Dice']:.4f} | FP: {m_before['FP']}")
axes[1].imshow(frangi_after, cmap="gray")
axes[1].set_title(f"Frangi APRÈS érosion FOV\nDice: {m_after['Dice']:.4f} | FP: {m_after['FP']}")
axes[2].imshow(bh_bin & fov_eroded, cmap="gray")
axes[2].set_title(f"Black-hat + FOV érodé\nDice: {m_bh['Dice']:.4f} | FP: {m_bh['FP']}")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "fix1_fov_erosion_comparison.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# FIX 2: Thin vessels / morphometry + bifurcation counting
# ---------------------------------------------------------
def morphometry(binary_vessels, valid_fov):
    vessels = binary_vessels.astype(bool) & valid_fov
    skel = skeletonize(vessels)
    dist = distance_transform_edt(vessels)
    diam = float((2 * dist[skel]).mean()) if skel.any() else 0.0

    # Count bifurcations: skeleton pixel with >= 3 skeleton neighbors in 3x3 window
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    neighbors = cv2.filter2D(skel.astype(np.uint8), -1, k)
    bifurcations = skel & (neighbors >= 3)

    return {
        "Vessel_pixels": int(vessels.sum()),
        "Vascular_density": float(vessels.sum() / (valid_fov.sum() + 1e-8)),
        "Skeleton_pixels": int(skel.sum()),
        "Mean_diameter_px": diam,
        "Bifurcation_points": int(bifurcations.sum()),
    }, skel, bifurcations

stats_frangi, skel_f, bif_f = morphometry(frangi_after, fov_eroded)
stats_bh, skel_bh, bif_bh = morphometry(bh_bin, fov_eroded)

# Plot skeleton with bifurcations highlighted in red
by, bx = np.where(bif_bh)
plt.figure(figsize=(7, 7))
plt.imshow(skel_bh, cmap="gray")
plt.scatter(bx, by, s=12, c="red", marker="o", label=f"Bifurcations ({len(bx)})")
plt.title("Squelette (Black-hat) et points de bifurcation")
plt.legend(loc="upper right")
plt.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "fix2_skeleton_bifurcations.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# FIX 3: TP / FP / FN error overlay + zoomed crop on thin vessels
# ---------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, in_c=1, out_c=1, features=(32, 64, 128, 256)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)
        ch = in_c
        for f in features:
            self.downs.append(DoubleConv(ch, f))
            ch = f
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        ch = features[-1] * 2
        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(ch, f, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(f * 2, f))
            ch = f
        self.final = nn.Conv2d(features[0], out_c, kernel_size=1)
    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for idx, skip in enumerate(reversed(skips)):
            x = self.ups[idx * 2](x)
            if x.shape[2:] != skip.shape[2:]:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat((skip, x), dim=1)
            x = self.ups[idx * 2 + 1](x)
        return self.final(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.eval()

inp = cv2.resize(green_clahe, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
with torch.no_grad():
    probs = torch.sigmoid(model(torch.from_numpy(inp[None, None]).to(device)))[0, 0].cpu().numpy()
pred_unet = cv2.resize((probs >= 0.5).astype(np.uint8), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
m_unet = compute_metrics(pred_unet, gt, fov_eroded)
stats_unet, _, _ = morphometry(pred_unet, fov_eroded)

def make_overlay(pred, gt_mask, valid_fov):
    p = pred & valid_fov
    g = gt_mask & valid_fov
    rgb = np.zeros((*gt_mask.shape, 3), dtype=np.uint8)
    rgb[p & g] = [0, 220, 0]       # TP = Green
    rgb[p & ~g] = [230, 50, 50]    # FP = Red
    rgb[~p & g] = [40, 120, 255]   # FN = Blue (missed thin vessels)
    return rgb

ov_unet = make_overlay(pred_unet, gt, fov_eroded)
# Zoom window on fine capillaries near the center-right retina
y1, y2, x1, x2 = 220, 420, 240, 440

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(ov_unet)
axes[0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="yellow", linewidth=2))
axes[0].set_title(f"U-Net (21_training) — TP=Vert | FP=Rouge | FN=Bleu\nDice: {m_unet['Dice']:.4f} | Sens: {m_unet['Sensitivity']:.4f}")
axes[1].imshow(ov_unet[y1:y2, x1:x2])
axes[1].set_title("Zoom : petits vaisseaux fins (FN en bleu)")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "fix3_unet_error_overlay_zoom.png", dpi=300)
plt.close()

# Save summary table CSV
summary = pd.DataFrame([
    {"Method": "Frangi (sans érosion FOV)", **m_before, **{"Bifurcation_points": None}},
    {"Method": "Frangi (FOV érodé)", **m_after, **stats_frangi},
    {"Method": "Black-hat (FOV érodé)", **m_bh, **stats_bh},
    {"Method": "U-Net (FOV érodé)", **m_unet, **stats_unet},
])
summary.to_csv(OUT_DIR / "section10_summary.csv", index=False)
print("\n=== Résumé Section 10 ===")
print(summary[["Method", "Dice", "Sensitivity", "Specificity", "FP", "FN", "Bifurcation_points"]].to_string(index=False))
print("\nFichiers générés dans:", OUT_DIR)
