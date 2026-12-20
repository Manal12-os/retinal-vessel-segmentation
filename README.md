# Retinal Vessel Segmentation (\`GDIAS\`)

End-to-end retinal vessel segmentation pipeline comparing classical image processing against a PyTorch **U-Net**, followed by error analysis and external generalization testing.

## Pipeline Overview

| Stage | Notebook | Summary | Main Outputs |
| :--- | :--- | :--- | :--- |
| **Partie 01** | \`Partie 01_Segmentation Classique des Vaisseaux Rétiniens.ipynb\` | Green-channel extraction, CLAHE, Gaussian blur, Frangi (\`black_ridges=True\`), Black-hat, Otsu, FOV masking, and vascular morphometry | \`results/partie_1/\` |
| **Partie 02** | \`Partie 02_Segmentation des Vaisseaux Rétiniens avec Deep Learning (U-Net).ipynb\` | 4-level U-Net (\`7,762,465\` params, \`512×512\`, FOV-masked BCE + Dice loss), training/validation split (16/4), and \`DRIVE-Test\` inference | \`models/unet_best.pth\`, \`results/partie_2/\` |
| **Partie 03** | \`Partie 03_Comparaison, Généralisation et Analyse des Résultats.ipynb\` | 4-method benchmark on \`DRIVE-Training\` (\`21_training\`), FP/FN error breakdown, and external evaluation on \`CHASE_DB1\` | \`results/partie_3/\` |

## Key Results

- **Partie 02 U-Net:** Best validation Dice **0.7734** (epoch 27); 20 \`DRIVE-Test\` predictions without ground truth.
- **Partie 03 \`21_training\`:** Black-hat Dice **0.7336** (Sens 0.6109, Spec 0.9933), U-Net Dice **0.7177** (Sens 0.6921, Spec 0.9710), Otsu Dice **0.1376**, Frangi Dice **0.0127**.
- **Partie 03 \`CHASE_DB1\` (8 test images):** Global Dice **0.6684**, IoU **0.5020**, Sensitivity **0.6765**, Specificity **0.9768**, Accuracy **0.9579**.

## Local Setup

Place datasets under \`data/data/\` (\`DRIVE-Training\`, \`DRIVE-Test\`, \`CHASE\`, \`STARE\`), weights at \`models/unet_best.pth\`, then run Jupyter Lab inside \`.venv\`.
Note: The 4-method table covers \`21_training\`, \`24_training_mask.gif\` is missing, and \`STARE\` annotations were not paired.
