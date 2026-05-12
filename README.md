# DRIL Classification Benchmark

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/AI-RESEARCHER-2024/DRIL-Classification-Benchmark)

A comprehensive deep learning benchmark for **Diabetic Retinopathy-related Inner Layer (DRIL)** detection on OCT imaging. This repository compares five CNN/ViT architectures against a fine-tuned RETFound foundation model using 5-fold cross-validation with held-out test evaluation.

---

## Interactive Demo

You can try the fine-tuned RETFound ensemble models directly in your browser without any setup. 
**[Launch the live Gradio app on Hugging Face Spaces](https://huggingface.co/spaces/AI-RESEARCHER-2024/DRIL-Classification-Benchmark)**

---

## Overview

DRIL (Disruption of Retinal Inner Layers) is a prognostic biomarker found in OCT scans of patients with diabetic macular edema. This project benchmarks the following architectures on a binary classification task (DRIL vs. No-DRIL):

| Model | Type | Backbone |
|---|---|---|
| DenseNet-121 | CNN | Dense connections |
| DenseNet-169 | CNN | Dense connections (deeper) |
| EfficientNet-B0 | CNN | Compound scaling |
| InceptionV3 | CNN | Inception modules |
| MobileNetV2 | CNN | Inverted residuals |
| RETFound | Vision Transformer | MAE pre-trained on retinal OCT |

---

## Repository Structure

```
dril-classification-benchmark/
|
|-- models/
|   |-- retfound_dril_v2.py         # RETFound pipeline (cropping -> CV -> fine-tuning -> evaluation)
|
|-- notebooks/
|   |-- Densenet121_drill.ipynb     # DenseNet-121 training and evaluation
|   |-- Densenet169_drill.ipynb     # DenseNet-169 training and evaluation
|   |-- Efficientbetb0DRIL_FINSAL_executed (1).ipynb  # EfficientNet-B0 training and evaluation
|   |-- InceptionV3_drill.ipynb     # InceptionV3 training and evaluation
|   |-- drilmobilenetnewFinetuned.ipynb  # MobileNetV2 training and evaluation
|
|-- configs/
|   |-- training_config.yaml        # Shared hyperparameters
|
|-- scripts/
|   |-- download_weights.py         # Helper to download model weights from Google Drive
|
|-- results/
|   |-- (generated outputs: .xlsx, .csv, .png are saved here by the training scripts)
|
|-- requirements.txt                # Python dependencies
|-- .gitignore                      # Git ignore rules
|-- LICENSE                         # MIT License
```

---

## Dataset

- **Dataset**: Private DRIL-OCT dataset
- **Classes**: DRIL (n=429), No-DRIL (n=394)
- **Preprocessing**: Fovea-centered 1 mm central region crop, CLAHE contrast enhancement
- **Splits**: 70% train / 15% val / 15% test (stratified, held-out test set)

> The dataset is not publicly distributed. To reproduce experiments, provide your own OCT images organized as:
> ```
> DRIL-DATASET/
>   Images/
>     dril/       # DRIL positive images (.jpeg / .jpg)
>     nodril/     # DRIL negative images
>   Labels/
>     dril/       # JSON annotation files with fovea coordinates
>     nodril/
> ```

---

## Pre-trained Weights

All fine-tuned RETFound checkpoints are stored in Google Drive, organized as follows:

**Drive folder:** https://drive.google.com/drive/folders/1MaenUEydngBCDaa-WqbwX8cGv5EzpYR_

| File | Strategy | Description |
|---|---|---|
| `RETFound_oct.pth` | Foundation | Pre-trained RETFound OCT weights (required by all fine-tuned models) |
| `retfound_v2_cv_fold[1-5]_best.pth` | Baseline | Head-only fine-tuning, 5 fold checkpoints |
| `retfound_v2_conservative_fold[1-5].pth` | Conservative | Top-4 ViT blocks unfrozen, 5 fold checkpoints |
| `retfound_v2_moderate_fold[1-5].pth` | Moderate | Top-8 ViT blocks unfrozen, 5 fold checkpoints |

> **Note:** No CNN model weights are included in Drive. The CNN baselines (DenseNet-121/169, EfficientNet-B0, InceptionV3, MobileNetV2) are trained and evaluated entirely within their respective Jupyter notebooks. Checkpoints can be generated locally by running the notebooks.

Use the provided download helper:
```bash
# Download RETFound_oct.pth + conservative fold checkpoints (recommended for demo)
python scripts/download_weights.py --mode demo --output_dir ./checkpoints

# Download a specific strategy
python scripts/download_weights.py --mode moderate --output_dir ./checkpoints

# Download everything
python scripts/download_weights.py --mode individual --output_dir ./checkpoints
```

The `RETFound_oct.pth` foundation checkpoint is included in the Drive folder and downloaded automatically by the helper script.

---

## Installation

**Requirements:** Python 3.8+, CUDA-capable GPU (recommended: 16 GB VRAM)

```bash
git clone https://github.com/ai-research-2025/dril-classification-benchmark.git
cd dril-classification-benchmark
pip install -r requirements.txt
```

For the RETFound model, also clone the MAE backbone:
```bash
git clone https://github.com/rmaphoh/RETFound_MAE.git
```

---

## Usage

### CNN Models (Jupyter Notebooks)

Open any notebook under `notebooks/` and run all cells. Each notebook handles:
- Data loading and augmentation
- Transfer learning with ImageNet pre-trained weights
- 5-fold cross-validation
- Evaluation (accuracy, AUC, sensitivity, specificity, MCC)

### RETFound Pipeline (Python Script)

The `models/retfound_dril_v2.py` script runs the full pipeline with configurable stages:

```bash
# Run the complete pipeline
python models/retfound_dril_v2.py --run_all

# Run individual stages
python models/retfound_dril_v2.py --run_crop       # Crop foveal regions
python models/retfound_dril_v2.py --run_split      # Create train/val/test splits
python models/retfound_dril_v2.py --run_cv         # 5-fold cross-validation
python models/retfound_dril_v2.py --run_ft         # Fine-tuning (Conservative + Moderate)
python models/retfound_dril_v2.py --run_attention  # Attention map visualization
python models/retfound_dril_v2.py --run_export     # Export predictions to CSV
```

Before running, update the path constants at the top of `retfound_dril_v2.py`:
```python
DRIL_IMG_DIR    = "/path/to/DRIL-DATASET/Images/dril/"
NODRIL_IMG_DIR  = "/path/to/DRIL-DATASET/Images/nodril/"
DRIL_JSON_DIR   = "/path/to/DRIL-DATASET/Labels/dril/"
NODRIL_JSON_DIR = "/path/to/DRIL-DATASET/Labels/nodril/"
BASE_DIR        = "/path/to/DRIL-DATASET"
RETFOUND_DIR    = "/path/to/RETFound_MAE"
RETFOUND_CKPT   = "/path/to/RETFound_oct.pth"
```

---

## Training Details

| Setting | Value |
|---|---|
| Image size | 224 x 224 |
| Batch size | 16 |
| CV folds | 5-fold stratified |
| Train/Val split (per fold) | 85% / 15% |
| Held-out test set | 15% of full dataset |
| Optimizer | AdamW (weight_decay=0.05) |
| LR schedule | Warmup (5 epochs) + Cosine decay |
| Loss | Label Smoothing BCE (smoothing=0.1) + class pos_weight |
| Augmentation | RandomCrop, Flip, Rotation, ColorJitter, RandomErasing |
| TTA | 4-view: base, H-flip, V-flip, rotation |
| Mixup | alpha=0.2, applied with p=0.5 per batch |

### RETFound Fine-tuning Strategies

| Strategy | Unfrozen Blocks | Head LR | Body LR | Epochs |
|---|---|---|---|---|
| Baseline | 0 (head only) | 1e-3 | - | 30 |
| Conservative | Top 4 | 5e-5 | 5e-6 | 40 |
| Moderate | Top 8 | 2e-5 | 2e-6 | 40 |

---

## Outputs

All outputs are saved to the `results/` directory (or the configured `OUTPUT_DIR`):

| File | Description |
|---|---|
| `retfound_v2_cv_results.xlsx` | Per-fold CV metrics |
| `retfound_v2_enhanced_results.xlsx` | Full comparison across all strategies |
| `retfound_v2_final_test_metrics.xlsx` | Held-out test set evaluation |
| `retfound_v2_final_test_predictions.csv` | Per-image predictions with probabilities |
| `retfound_v2_cv_training_history.png` | Loss/accuracy curves |
| `retfound_v2_cv_metrics.png` | Per-fold metric bar charts |
| `retfound_v2_roc_curves.png` | ROC curves for all folds |
| `retfound_v2_confusion_matrices.png` | Confusion matrices |
| `retfound_v2_attention_maps.png` | ViT self-attention visualizations |

---

## Evaluation Metrics

- **Accuracy** - overall classification accuracy
- **Sensitivity** (Recall) - true positive rate for DRIL detection
- **Specificity** - true negative rate for No-DRIL
- **AUC** - area under the ROC curve
- **MCC** - Matthews Correlation Coefficient (robust to class imbalance)
- **Threshold** - Youden-J optimized decision threshold

---

## HuggingFace Demo

An interactive Gradio demo is available for single-image inference. The demo uses
5-fold ensemble inference with the RETFound fine-tuned models, matching the evaluation
methodology used in the paper.

| Model | Strategy | Ensemble |
|---|---|---|
| RETFound - Conservative | Top-4 ViT blocks unfrozen | Average of 5 fold checkpoints |
| RETFound - Moderate | Top-8 ViT blocks unfrozen | Average of 5 fold checkpoints |
| RETFound - Baseline CV | Head-only fine-tuning | Average of 5 fold checkpoints |

See the `huggingface_demo/` directory and the deployment guide in `huggingface_demo/README.md`.

The Gradio app will **auto-download** the required checkpoints from Google Drive on first
startup if they are not present locally.

---

## Citation

If you use this code or the pre-trained weights in your research, please cite:

```bibtex
@misc{dril-classification-benchmark,
  title        = {DRIL Classification Benchmark: CNN and RETFound Comparison on OCT Imaging},
  year         = {2026},
  howpublished = {\url{https://github.com/ai-research-2025/dril-classification-benchmark}},
}
```

If you use RETFound, please also cite:

```bibtex
@ARTICLE{Zhou2023-bn,
  title    = "A foundation model for generalizable disease detection from retinal images",
  author   = "Zhou, Yukun and Chia, Mark A and Wagner, Siegfried K and Ayhan, Murat S and Williamson, Dominic J and Struyven, Robbert R and Liu, Timing and Xu, Moucheng and Lozano, Mateo G and Woodward-Court, Peter and Kihara, Yuka and {UK Biobank Eye \& Vision Consortium} and Altmann, Andre and Lee, Aaron Y and Topol, Eric J and Denniston, Alastair K and Alexander, Daniel C and Keane, Pearse A",
  journal  = "Nature",
  volume   =  622,
  number   =  7981,
  pages    = "156--163",
  month    =  oct,
  year     =  2023,
  language = "en"
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

The RETFound model weights are subject to their own license terms as specified in the [RETFound repository](https://github.com/rmaphoh/RETFound_MAE).
