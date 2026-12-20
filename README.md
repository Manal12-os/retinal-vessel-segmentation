# Retinal Vessel Segmentation

An end-to-end retinal vessel segmentation pipeline combining
classical image processing and deep learning using PyTorch.

The project includes image preprocessing, vessel segmentation,
vascular morphometry, quantitative evaluation, error analysis
and external generalization on an independent dataset.

## Features

- Green-channel extraction and CLAHE preprocessing
- Gaussian filtering and field-of-view (FOV) masking
- Frangi multiscale vessel enhancement
- Morphological Black-hat filtering
- Otsu thresholding
- U-Net segmentation using PyTorch
- Vascular density, thickness and bifurcation estimation
- Skeletonization and thin-vessel analysis
- False-positive and false-negative analysis
- External generalization on CHASE_DB1
- Automated CSV and PNG result exports

## Pipeline Overview

| Stage | Description | Outputs |
|---|---|---|
| Partie 01 | Classical segmentation, preprocessing and vascular morphometry | `results/partie_1/` |
| Partie 02 | U-Net training, validation and DRIVE-Test inference | `models/unet_best.pth`, `results/partie_2/` |
| Partie 03 | Multi-method benchmark, error analysis and external generalization | `results/partie_3/` |

## Datasets

| Dataset | Images Used | Purpose |
|---|---:|---|
| DRIVE-Training | 20 | Classical segmentation evaluation |
| DRIVE train split | 16 | U-Net training |
| DRIVE validation split | 4 | Model selection and method comparison |
| DRIVE-Test | 20 | Segmentation inference |
| CHASE_DB1 | 8 | External generalization |

The DRIVE validation split uses image IDs 21, 22, 36 and 38,
with a fixed random seed of 42.

Evaluation is performed inside the field of view using
manual vessel annotations as ground truth.

### Dataset Sources

- DRIVE: https://drive.grand-challenge.org/
- CHASE_DB1: https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/

The datasets must be downloaded separately and organized
according to the expected directory structure.

## U-Net Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Architecture | 4-level U-Net |
| Trainable parameters | 7,762,465 |
| Input resolution | 512 x 512 |
| Training images | 16 |
| Validation images | 4 |
| Epochs | 30 |
| Batch size | 2 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | FOV-masked BCE + Dice loss |
| Prediction threshold | 0.5 |
| Random seed | 42 |

The best checkpoint is selected using the validation Dice
score and saved to `models/unet_best.pth`.

Best validation Dice during training: **0.77397**
at epoch 27.

## Results

### DRIVE Validation

Mean per-image metrics on four validation images.
All values are expressed as percentages.

| Method | Dice | IoU | Sensitivity | Specificity | Accuracy |
|---|---:|---:|---:|---:|---:|
| Frangi | 64.14 | 47.24 | 48.94 | 99.49 | 92.83 |
| Black-hat | 70.35 | 54.29 | 57.71 | 99.06 | 93.64 |
| Otsu | 35.62 | 21.74 | 83.40 | 57.15 | 60.49 |
| **U-Net** | **77.73** | **63.61** | 78.95 | 96.40 | **94.10** |

### External Generalization: CHASE_DB1

Mean per-image metrics on eight external test images,
without retraining or dataset-specific parameter tuning.

| Method | Dice | IoU | Sensitivity | Specificity | Accuracy |
|---|---:|---:|---:|---:|---:|
| Frangi | 38.65 | 24.00 | 42.17 | 92.29 | 87.69 |
| Black-hat | 57.19 | 40.09 | 66.87 | 93.18 | 90.80 |
| Otsu | 19.92 | 11.09 | 88.85 | 28.22 | 33.82 |
| **U-Net** | **62.40** | **46.03** | 83.88 | 90.97 | 90.29 |

### Main Findings

- U-Net achieves the highest Dice score on both datasets.
- Black-hat provides the strongest classical segmentation results.
- Frangi achieves high specificity but misses some thin vessels.
- Otsu provides high sensitivity at the cost of false positives.
- U-Net Dice decreases by 15.33 percentage points between
  DRIVE validation and CHASE_DB1.
- External generalization remains challenging because of
  differences in image acquisition, resolution and population.

## Project Structure

Expected directory structure:

```text
retinal-vessel-segmentation/
├── Partie 01_*.ipynb
├── Partie 02_*.ipynb
├── Partie 03_*.ipynb
├── README.md
├── data/
│   ├── DRIVE-Training/
│   │   ├── Images/
│   │   ├── 1st_manual/
│   │   └── Mask/
│   ├── DRIVE-Test/
│   │   ├── Images/
│   │   └── mask/
│   ├── CHASE/
│   │   └── test/
│   │       ├── images/
│   │       ├── 1st_manual/
│   │       └── mask/
│   └── prepared/
├── models/
│   └── unet_best.pth
└── results/
    ├── partie_1/
    ├── partie_2/
    └── partie_3/
```

The prepared data, trained checkpoint and result directories
are generated during notebook execution.

The CHASE_DB1 subset must contain eight matched images,
manual annotations and FOV masks in the naming format
expected by Partie 03.

## Installation

Clone the repository:

```bash
git clone https://github.com/Manal12-os/retinal-vessel-segmentation.git
cd retinal-vessel-segmentation
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

For Fish shell:

```fish
source .venv/bin/activate.fish
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib opencv-python \
    scikit-image scikit-learn scipy pillow tqdm \
    torch torchvision jupyterlab ipykernel
```

A CUDA-compatible GPU and an appropriate PyTorch installation
are recommended for U-Net training.

## Usage

Launch JupyterLab from the project root:

```bash
jupyter lab
```

Execute the notebooks in the following order:

1. Partie 01 — Classical retinal vessel segmentation
2. Partie 02 — Deep learning segmentation with U-Net
3. Partie 03 — Comparison, generalization and error analysis

Restart the kernel and run all cells in each notebook
before proceeding to the next one.

The notebooks support optional environment variables:

- `RETINAL_PROJECT_DIR`: project root directory.
- `CHASE_TEST_DIR`: external CHASE_DB1 test directory.

## Outputs

Generated outputs include:

- Binary vessel segmentation masks
- Vessel skeletons
- Vascular morphometric measurements
- Training and validation curves
- Saved U-Net checkpoint
- Per-image evaluation metrics
- Macro and micro evaluation metrics
- False-positive and false-negative visualizations
- Thin-vessel analysis
- Cross-dataset comparison figures

## Limitations

- The U-Net validation set contains only four images.
- External evaluation uses eight CHASE_DB1 images.
- Local DRIVE-Test images have no available manual vessel
  annotations, so only inference results are reported.
- Inter-observer agreement was not evaluated because
  secondary annotations were unavailable locally.
- Vascular thickness is measured in pixels.
- Bifurcation candidates are image-based estimates.
- Training results may vary across hardware and environments.

## Technologies

- Python
- JupyterLab
- PyTorch
- OpenCV
- NumPy
- Pandas
- SciPy
- scikit-image
- scikit-learn
- Matplotlib

## References

- Staal et al. (2004). Ridge-Based Vessel Segmentation
  in Color Images of the Retina.
  https://doi.org/10.1109/TMI.2004.825627

- Frangi et al. (1998). Multiscale Vessel Enhancement Filtering.
  https://doi.org/10.1007/BFb0056195

- Fraz et al. (2012). An Ensemble Classification-Based
  Approach Applied to Retinal Blood Vessel Segmentation.
  https://doi.org/10.1109/TBME.2012.2205687

- Ronneberger et al. (2015). U-Net: Convolutional Networks
  for Biomedical Image Segmentation.
  https://arxiv.org/abs/1505.04597

## Disclaimer

This project is intended for educational and research purposes.
It has not been clinically validated and must not be used
for medical diagnosis or clinical decision-making.

Dataset usage and redistribution must comply with the
respective dataset licenses.
