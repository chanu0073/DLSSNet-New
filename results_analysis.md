## Results Analysis (Subject 7)

| Protocol | Result | Notes |
|----------|--------|-------|
| Combined sessions, oracle (official code) | **98.61%** | Way above paper's 93.40% |
| Cross-session, oracle (`getAllDataloader`) | **85.07%** (best: statenum=64) | Honest generalization |
| Paper's Table 1 | **93.40%** | Between both — not reproducible by either method |

### Key findings:

1. **Official code (combined sessions) gives 98.61%** — 5% above the paper's 93.40%. Even the official code doesn't reproduce its own paper.

2. **Cross-session gives 85.07%** — comparable to baselines (DeepConvNet 84.72%, EEG Conformer 87.85%). This is a realistic, reproducible number.

3. **Neither protocol matches the paper** — the reported 93.40% is unattainable with the code provided. Combined sessions overestimates (98.61%), cross-session underestimates (85.07%).

4. **Validation overfitting**: With cross-session, validation reached 100% for statenum=32 (only 36 val trials, 9 per class) but test was only 81.94% — clear overfitting to the tiny validation set.

### Recommended conclusion for paper:

The DLSSNet paper has **three layers of reproducibility issues**:
1. **Protocol mismatch**: Combined sessions ≠ cross-session  
2. **All baselines inflated**: Every model gets +11-19% under the same protocol  
3. **Paper's own numbers unreproducible**: Official code gives 98.61% vs claimed 93.40%
