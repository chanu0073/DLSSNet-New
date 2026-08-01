# DLSSNet Repository Analysis Report

**Paper**: *Interpretable Dual-Layer State Space Net for Capturing Fine-Grained Temporal Features in EEG-based Motor Imagery BCIs*

---

## 1. Overview

This repository contains the official PyTorch implementation of **DLSSNet (Dual-Layer State Space Net)**, a deep learning model for EEG-based Motor Imagery (MI) Brain-Computer Interface (BCI) classification. The model introduces a dual-layer architecture with:
- A **gPool (gPooling)** mechanism for adaptive temporal feature selection
- An **encoder-decoder transformer** structure with learnable state representations
- An **orthogonality constraint** on learned state bases for interpretability

---

## 2. Repository Structure

```
DLSSNet/
├── DataLoader/                    # Data loading utilities
│   ├── DataLoader.py              # Generic dataloaders (PhysioNet, DAEP, etc.)
│   ├── GetBci2a.py                # BCI Competition IV 2a specific loader
│   └── utils.py                   # Matrix/SPD manifold operations
├── Model/
│   ├── DLSSNet/                   # Proposed DLSSNet model
│   │   ├── model_zhengjiao.py     # Main model: PatchEmbedding -> Encoder -> Decoder -> ClassificationTransHead
│   │   ├── layers_zhengjiao.py    # Low-level layers: Conv2dWithConstraint, gPool, MultiHeadAttention, etc.
│   │   ├── args_zjBCIsingletrain_val.py        # Config: single-subject training
│   │   └── args_multiStatenumzjBCIsingletrain_val.py  # Config: multi-state-number search
│   ├── ConFormer/                 # EEG ConFormer baseline
│   ├── ConFormer_forAnalysis/     # ConFormer variant for analysis
│   ├── baseline_FBCNet/           # FBCNet + EEGNet + DeepConvNet baselines
│   └── baseLine_MATT/             # MAtt (Manifold Attention) baseline
├── Trainer/
│   └── trainermodel_decoder_zhengjiaoyueshu_single_withouttest.py  # Training loop
├── Metrics/
│   └── metrics.py                 # Accuracy, Balanced Accuracy, F1, etc.
├── utils/
│   ├── My_loss.py                 # Orthogonality regularization loss
│   ├── arg_utils.py               # Argument parsing, seed init
│   ├── data_utils.py              # Checkpointing, augmentation (image-focused)
│   ├── algorithm_utils.py         # Clustering, image utilities
│   └── visualize_utils.py         # GradCAM visualization (image-focused)
├── Visualization/
│   └── plot_topomap.py            # EEG topomap plotting (MNE)
├── Analysis/                      # Confusion matrix notebooks
├── GroupTraining.py               # Multi-subject k-fold training entry point
├── SingleTraining.py              # Single-subject training entry point
├── kmeans_clustering.py           # K-means clustering of learned states
├── Netweights/                    # Pre-trained model weights (all models)
├── results/                       # Per-subject HTML reports + summary Excel
└── README.md                      # Brief readme with dataset link
```

---

## 3. DLSSNet Architecture

### 3.1 Model Pipeline (`Model/DLSSNet/model_zhengjiao.py:59-108`)

```
Input: (batch, 22 EEG channels, 438 timepoints)
  │
  ├── PatchEmbedding
  │   ├── Spatial Conv2dWithConstraint (22x1 kernel) → d_model channels
  │   └── Temporal Conv2dWithConstraint (1x16 kernel, stride=1) → patches
  │   └── Projection Conv2d (1x1) → (batch, num_frames, d_model)
  │
  ├── Encoder (with gPooling)
  │   ├── PositionalEncoding
  │   ├── Pool (gPool): learnable scoring → softmax/sigmoid → binary mask
  │   │   └── Retains top-(1-low_p) fraction of patches
  │   └── MultiHeadAttention_Enc + PoswiseFeedForwardNet
  │
  ├── ClassificationTransHead
  │   ├── Learns `statenum` learnable summary tokens (orthogonally initialized)
  │   ├── MultiHeadAttention (tokens attend to encoder output)
  │   └── FC: (statenum*d_model) → 256 → 32 → n_classes (4)
  │
  └── DecoderLayer
      ├── Cross-attention: encoder embeddings (queries) × learned states (keys/values)
      └── Reconstruction loss (MSE between decoder output and input embedding)
```

### 3.2 Key Innovations
1. **gPool (Graph Pooling)**: Adaptive frame selection using learnable scores, filtering frames below threshold (`low_p=0.5`)
2. **Learned State Bases**: `ClassificationTransHead` maintains orthogonally-initialized summary tokens as interpretable state prototypes
3. **Orthogonality Constraint**: Regularization loss `||W^T W - I||_F` on state bases for disentangled representations
4. **Decoder for Reconstruction**: Forces states to preserve fine-grained temporal information

### 3.3 Loss Function
- **Classification Loss**: CrossEntropy (4-class MI)
- **Reconstruction Loss**: MSE (decoder output vs. encoder embedding)
- **Orthogonality Loss**: Frobenius norm of `W^T W - I`
- **Total Loss**: `cls_loss + α * dec_loss + reg_loss` (α=1, reg_factor=1)

---

## 4. Dataset

### 4.1 Primary: BCI Competition IV 2a
- **Format**: MATLAB `.mat` files
- **Files per subject**:
  - `BCIC_S{subject:02d}_T.mat` (training session) — contains `x_train`, `y_train`
  - `BCIC_S{subject:02d}_E.mat` (evaluation session) — contains `x_test`, `y_test`
- **Dimensions**: 22 EEG channels × 438 timepoints (cropped from indices 124:562 of 750)
- **4 classes**: left hand (0), right hand (1), foot (2), tongue (3)
- **9 subjects**: 1–9
- **Training split**: 8:1 train:valid ratio using stratified split per class

### 4.2 Secondary (Referenced but not primary)
- **PhysioNet Motor Imagery**: `.mat` files per subject
- **DEAP Dataset**: Emotion recognition (used in ConFormer baseline)

---

## 5. Configurations

### 5.1 DLSSNet Default Config (`args_zjBCIsingletrain_val.py`)
| Parameter | Value |
|-----------|-------|
| `d_model` | 60 |
| `len_window` | 16 |
| `frame_stride` | 1 |
| `num_frame` | 438 |
| `statenum` | 23 |
| `num_head` | 1 |
| `encoder_num_layers` | 1 |
| `low_p` | 0.5 |
| `dropout` | 0.5 |
| `epochs` | 6000 |
| `batch_size` | 10 |
| `lr` | 0.0002 |
| `optimizer` | Adam (β1=0.5, β2=0.999) |
| `scheduler` | MultiStepLR (gamma=0.5 at final epoch) |

### 5.2 Multi-State-Num Config (`args_multiStatenumzjBCIsingletrain_val.py`)
- Searches `statenum` from 23 to 23 (single value, but code supports array)
- `d_model` = 64, `epochs` = 3000, `batch_size` = 4
- Same model name and path structure

---

## 6. Pre-trained Weights

Available under `Netweights/` for all models with 9-fold cross-validation:

| Model | Weight File Pattern |
|-------|-------------------|
| **DLSSNet** (proposed) | `Netweights/DLSSNet/ckpl/Fold{01-09}/Conv+TransFormer+GPoolingV2+ClassTransHead+decoder+正交约束_best_params.pkl` |
| **EEG ConFormer** | `Netweights/EEGconformer/ckpl/Fold{01-09}/Conformer_best_params.pkl` |
| **EEG ConFormer (no pooling)** | `Netweights/EEGConformerwithoutpooling/ckpl/Fold{01-09}/Matt_best_params.pkl` |
| **EEGNet** | `Netweights/EEGNet/ckpl/Fold{01-09}/BaseLine-EEGNet_best_params.pkl` |
| **DeepConvNet** | `Netweights/deepconv/ckpl/Fold{01-09}/DeepConv_best_params.pkl` |
| **mATT** | `Netweights/matt/ckpl/Fold{01-09}/mATT_baseline_best_params.pkl` |

---

## 7. Results

HTML reports per subject are in `results/`:
- `DLSSNet_sub01.html` through `DLSSNet_sub09.html`
- Baseline reports: `EEG ConFormer_sub*.html`, `EEGNet_sub*.html`, `deepconvNet_sub*.html`, `matt_sub*.html`
- Summary: `results/results.xlsx`, `results/predicts.xlsx`

---

## 8. What's Missing / Needed to Run the Model

### 8.1 Dataset — **BCI Competition IV 2a**

The dataset is **not** included in this repo. Download link:
- https://github.com/CECNL/MAtt?tab=readme-ov-file (cited in README)
- The files needed: `BCIC_S{01..09}_T.mat` and `BCIC_S{01..09}_E.mat`

**Expected file structure:**
```
/path/to/BCICIV_2a_mat/
├── BCIC_S01_T.mat
├── BCIC_S01_E.mat
├── BCIC_S02_T.mat
├── BCIC_S02_E.mat
...
├── BCIC_S09_T.mat
└── BCIC_S09_E.mat
```

### 8.2 Missing Dependencies (No `requirements.txt`)

The code requires (hand-verified from imports):

| Package | Purpose |
|---------|---------|
| `torch` (≥1.11) | Core deep learning framework |
| `torchmetrics` | Accuracy metric (`tf.accuracy`) |
| `numpy` | Array processing |
| `scipy` | .mat file loading |
| `einops` | Tensor rearranging (`rearrange`) |
| `pandas` | Results saving |
| `tqdm` | Progress bars |
| `tensorboard` | Logging |
| `matplotlib` | Plotting |
| `scikit-learn` | Metrics (F1, etc.) |
| `mne` | Topomap visualization |
| `pyyaml` | Config loading |
| `albumentations` | Image augmentation (for image tasks, not EEG) |
| `torchvision` | Image utilities |

### 8.3 Hardcoded Paths to Fix

All configs have hardcoded paths from the original author's machine:

| File | Path to Change |
|------|---------------|
| `Model/DLSSNet/args_zjBCIsingletrain_val.py:33` | `data_path = '/home/wangkaixuan/Code/data/BCICIV_2a_mat/'` |
| `Model/DLSSNet/args_multiStatenumzjBCIsingletrain_val.py:34` | Same |
| `Model/DLSSNet/args_zjBCIsingletrain_val.py:49` | `savepath = '/disks/HDD2/wangkaixuan/...'` |
| `Model/DLSSNet/args_multiStatenumzjBCIsingletrain_val.py:50` | Same |
| `Model/ConFormer/arg_BCI.py` | `D:/2023Experiment/DATA/deap/all` |
| `Model/baseLine_MATT/args_BCI_loso.py` | `C:/2023Experiment/DATA/Data/` |
| `Model/baseLine_MATT/args_BCI_singlesub.py` | `C:/2023Experiment/DATA/Data/BCICIV_2a_mat` |

### 8.4 Import Bug in `SingleTraining.py`

**File**: `SingleTraining.py:10,14`
```python
from Model.GPoolingwithdecoderForAnalysis3.args_zjBCIsingletrain_val import data_config
from Model.GPoolingwithdecoderForAnalysis3.model_zhengjiao import Net
```

`GPoolingwithdecoderForAnalysis3` does **not exist** in the repo. Should be:
```python
from Model.DLSSNet.args_zjBCIsingletrain_val import data_config
from Model.DLSSNet.model_zhengjiao import Net
```

### 8.5 `GroupTraining.py` Also Has a Broken Import

`GroupTraining.py:16`: imports `Trainer.trainermodel_multistatenum` which does not exist in `Trainer/`. The correct trainer is `Trainer.trainermodel_decoder_zhengjiaoyueshu_single_withouttest`.

---

## 9. Steps to Run

```bash
# 1. Install dependencies
pip install torch torchmetrics numpy scipy einops pandas tqdm tensorboard matplotlib scikit-learn pyyaml mne

# 2. Download BCI Competition IV 2a dataset
#    From: https://github.com/CECNL/MAtt (or direct: http://bnci-horizon-2020.eu/database/data-sets)
#    Place .mat files in a directory, e.g. ./data/BCICIV_2a_mat/

# 3. Update data path in config
#    Edit Model/DLSSNet/args_zjBCIsingletrain_val.py:
#    data_path = '/your/path/to/BCICIV_2a_mat/'

# 4. Fix imports in SingleTraining.py (if using it):
#    Change Model.GPoolingwithdecoderForAnalysis3 -> Model.DLSSNet

# 5. Run training
python GroupTraining.py   # multi-subject with state number search
# or
python SingleTraining.py  # single-subject training
```
