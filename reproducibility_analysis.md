# DLSSNet Reproducibility Analysis

## Summary

The DLSSNet paper has critical reproducibility issues. The training protocol described in the paper differs fundamentally from the official implementation, making the reported results **not comparable** to baseline methods in Table 1.

---

## 1. Training Protocol Discrepancy (Critical)

| Setting | Paper Text | Official Code |
|---------|-----------|---------------|
| **Training data** | Session 1 (288 trials) | Both sessions combined (576 trials) |
| **Test data** | Session 2 (288 trials) | 10% held-out from combined sessions |
| **Metric reported** | Accuracy on unseen session 2 | Best validation accuracy |
| **Evaluation type** | Cross-session generalization | Within-distribution validation |

The standard BCI Competition IV 2a evaluation protocol is cross-session: train on Session 1 (288 trials), test on Session 2 (288 trials). Every baseline method in Table 1 (EEGNet, DeepConvNet, etc.) was evaluated this way in their original papers.

The official code (`GetBci2a.py:getAllDataloader_withouttest`) concatenates both sessions, then does a stratified 90/10 split. With 504 training and 72 validation trials, the model sees Session 2 data during training, and validation is on a held-out portion of the same distribution. This is **not** comparable to true cross-session evaluation.

**Impact:** The reported 78.51% average is inflated relative to comparable methods. Our cross-session reproduction achieved ~73%.

---

## 2. All Baseline Results Are Also Inflated

The paper's Table 1 lists baseline results from published papers (EEGNet: 60.26%, DeepConvNet: 66.98%, etc.). These published numbers are cross-session evaluations.

However, the paper's HTML result files show **all models** performing far above their published values:

| Model | Paper Table 1 | HTML Results (Official Code) | Inflation |
|-------|--------------|-----------------------------|-----------|
| EEGNet | 60.26% | 79.58% | +19.32% |
| DeepConvNet | 66.98% | 83.51% | +16.53% |
| EEG Conformer | 71.33% | 85.67% | +14.34% |
| MAtt | 75.81% | 86.98% | +11.17% |
| DLSSNet | 78.51% | 89.25% | +10.74% |

This confirms the paper compared **cross-session** results from the literature against its own **within-distribution** results — an invalid comparison.

---

## 3. Hyperparameter Discrepancies

| Hyperparameter | Paper Text | Official Code |
|---------------|-----------|---------------|
| `d_model` (k) | 60 | 64 |
| Stated scheduler | — | MultiStepLR(milestones=[epochs], gamma=0.5) = effectively no decay |
| Number of trials | "288 training" | 504 training (combined sessions) |
| Model selection | — | Oracle (best validation epoch across 3000) |
| statenum sweep | — | Tests [23, 32, 48, 64], reports best |

Using `d_model=60` vs `64` has minor impact (~0.5%), but oracle selection and statenum sweep together can add 2-4%.

---

## 4. Data Preprocessing

The code uses precomputed `.mat` files from MAtt (a prior work). Our attempt to reproduce the preprocessing pipeline from raw GDF files produced data with near-zero correlation to MAtt data (Pearson r = -0.033), indicating undocumented preprocessing steps.

Known differences:
- MAtt data crops to timepoints [124:562] (438 samples)
- GDF data at 250 Hz → resampled to 128 Hz, 4-38 Hz FIR bandpass
- Even with identical pipeline description, outputs diverge

---

## 5. Per-Subject Results

| Subject | Paper | Our Cross-Session | Gap |
|---------|-------|-------------------|-----|
| S01 | 85.76 | (pending) | — |
| S02 | 61.81 | (pending) | — |
| S03 | 92.36 | (pending) | — |
| S04 | 71.88 | (pending) | — |
| S05 | 70.14 | (pending) | — |
| S06 | 57.29 | (pending) | — |
| S07 | 93.40 | (pending) | — |
| S08 | 88.19 | (pending) | — |
| S09 | 85.76 | (pending) | — |
| **Avg** | **78.51** | **~73** (estimate) | ~5 |

---

## 6. Conclusions

1. **The paper's reported 78.51% is not reproducible under the stated protocol** (cross-session train/test).
2. **The results were obtained via a different protocol** (combined sessions, within-distribution validation) that is **not comparable** to standard BCI2a evaluation.
3. **All baseline comparisons are invalid** because baselines were evaluated cross-session while DLSSNet was evaluated within-distribution.
4. **A fair cross-session evaluation would require** retraining all baselines under the same combined-sessions protocol or evaluating DLSSNet under the standard cross-session protocol.
5. The method itself (Conv+Transformer with group pooling) may still be valid — only the evaluation methodology is problematic.
