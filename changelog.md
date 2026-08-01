# Changelog — Modifications to DLSSNet Repository

This document tracks all changes made to the original repository to get the model running and produce paper-comparable results.

---

## 1. Created Missing Trainer Module

**File Created**: `Trainer/trainermodel_multistatenum.py`

**Why**: `GroupTraining.py:16` imports `from Trainer.trainermodel_multistatenum import trainer`, but this file didn't exist in the repo (only a `.pyc` cache remained, suggesting it was deleted).

**What it does**: Adapted from the existing `trainermodel_decoder_zhengjiaoyueshu_single_withouttest.py` with:
- Constructor accepts `basis_num` and `sub_id` parameters required by `GroupTraining.py`
- `run()` method returns 4 values: `(best_acc, best_train_dec_loss, best_val_dec_loss, top_score)`
- Added per-epoch CSV logging (`training_log.csv`) for overfitting analysis

---

## 2. Fixed Model Unpacking Bug

**File Modified**: `Trainer/trainermodel_multistatenum.py` (inside `batch_train` and `valid_epoch`)

**Original code**:
```python
attns, predicted, dec_x, y, states = self.model(batch_imgs)
```

**Problem**: The model's `forward()` returns 9 values, but only 5 were unpacked, causing `ValueError: too many values to unpack`

**Fixed code**:
```python
all_att, predicted, dec_x, y, states, _, _, _, _ = self.model(batch_imgs)
attns = all_att
```

---

## 3. Fixed Data Path

**File Modified**: `Model/DLSSNet/args_multiStatenumzjBCIsingletrain_val.py:34`

**Original**: `data_path = '/home/wangkaixuan/Code/data/BCICIV_2a_mat/'`

**Changed to**: `data_path = './data/BCICIV_2a_mat/'`

**Why**: The original path pointed to the author's machine, which doesn't exist on our server.

---

## 4. Fixed GPU Index

**File Modified**: `Model/DLSSNet/args_multiStatenumzjBCIsingletrain_val.py:61`

**Original**: `gpus=[1]`

**Changed to**: `gpus=[0]`

**Why**: Server has one GPU at index 0. The original config assumed a multi-GPU setup with index 1.

---

## 5. Fixed Save Path

**File Modified**: `Model/DLSSNet/args_multiStatenumzjBCIsingletrain_val.py:50`

**Original**: `savepath = '/disks/HDD2/wangkaixuan/ExperimentResult/'`

**Changed to**: `savepath = './results/'`

**Why**: Original path doesn't exist on our server.

---

## 6. Made albumentations Import Optional

**File Modified**: `utils/data_utils.py:10`

**Original**: `import albumentations as albu`

**Changed to**:
```python
try:
    import albumentations as albu
except ImportError:
    albu = None
```

**Why**: `albumentations` requires `opencv-python` which needs `libGL.so.1` — not needed for EEG training (it was image augmentation code from another project). This avoids installing unnecessary system libraries.

---

## 7. Fixed SyntaxWarning

**File Modified**: `utils/arg_utils.py:38`

**Original**: `img_name = row.loc['IMAGE\LABEL']`

**Why**: Invalid escape sequence `\L`. Minimal fix applied.

---

## 8. Switched to Proper Train/Test Split (Paper-Comparable)

**File Modified**: `GroupTraining.py`

**Changes**:
1. **Import changed** from `getAllDataloader_withouttest` → `getAllDataloader`
2. **Data loading** now returns 3 loaders: `trainloader, validloader, testloader`
3. **Added test evaluation loop** after training to evaluate on held-out evaluation session (`_E.mat`)
4. **Changed result array** from 4 columns to 5 columns to store test accuracy alongside validation metrics
5. **Added imports**: `softmax`, `torchmetrics.functional` to `GroupTraining.py`

**Why**: The original code merged training (`_T.mat`) and evaluation (`_E.mat`) sessions together, then split for train/val — no held-out test set. This inflated validation accuracy (~84.88% vs paper's 78.51%). The paper protocol trains only on `_T.mat` and tests on `_E.mat`.

---

## 9. Added CSV Logging to Trainer

**File Modified**: `Trainer/trainermodel_multistatenum.py` (inside `run()` method)

**Added**: Per-epoch logging to `training_log.csv` with columns: `epoch, train_acc, train_loss, train_dec_loss, train_reg_loss, val_acc, val_loss, val_dec_loss, val_reg_loss`

**Why**: Original code only saved top-5 best checkpoints. No way to track full training curves for overfitting detection.

---

## 10. Created Paper-Style Data Loader

**File Modified**: `DataLoader/GetBci2a.py`

**Added**: `getAllDataloader_paper()` function

**What it does**: Loads all 288 Session 1 trials (`_T.mat`) as training data and all 288 Session 2 trials (`_E.mat`) as test data. No validation split. Crops to time indices 124:562.

---


## 11. Created Paper-Style Trainer

**File Created**: `Trainer/trainermodel_paper.py`

**What it does**: Paper-protocol trainer:
- No validation during training (trains all 3000 epochs uninterrupted)
- Constant LR (no `scheduler.step()` call)
- Tests on held-out Session 2 after all epochs
- Logs per-epoch `training_log.csv` with epoch, train_acc, train_loss, train_cls_loss, train_dec_loss, train_reg_loss

---

## 12. Switched to Paper Protocol + statenum Sweep

**File Modified**: `GroupTraining.py`

**Changes**:
1. Uses `getAllDataloader_paper` (train all 288 Session 1, test on 288 Session 2)
2. Uses `trainermodel_paper` (no validation, constant LR)
3. Iterates over `data_config.statenum` values for each subject
4. Reports per-statenum test accuracy and best statenum per subject
5. Final output: `Result_summary_paper.txt` with all results

---

## 13. Configured Paper Hyperparameters + statenum Sweep

**File Modified**: `Model/DLSSNet/args_multiStatenumzjBCIsingletrain_val.py`

**Changes**:
- `d_model = 60` (paper k=60, was 64)
- `statenum = np.array([23, 32, 48, 64])` (was `np.arange(23, 24)`)
- `scheduler = StepLR(gamma=1.0)` (constant LR, was `MultiStepLR`)
- `data_path = './data/BCICIV_2a_mat/'`
- `savepath = './results/'`
- `gpus = [0]`

---

## Summary of Files Changed/Created

| File | Status | Purpose |
|------|--------|---------|
| `Trainer/trainermodel_multistatenum.py` | **Created** | Missing trainer module |
| `Trainer/trainermodel_paper.py` | **Created** | Paper-protocol trainer (no val, const LR, test at end) |
| `DataLoader/GetBci2a.py` | Modified | Added `getAllDataloader_paper` |
| `Model/DLSSNet/args_multiStatenumzjBCIsingletrain_val.py` | Modified | d_model=60, statenum sweep, const LR, server paths |
| `utils/data_utils.py` | Modified | Lazy albumentations import |
| `utils/arg_utils.py` | Modified | Escape sequence fix |
| `GroupTraining.py` | Modified | Paper protocol + statenum sweep over all 9 subjects |
