"""Quick test: run DLSSNet on GDF-processed data for subject 7, compare with MAtt."""
"""Compare GDF-processed data with MAtt data statistics."""
import numpy as np
from scipy import io
from scipy.stats import f_oneway

DATA_DIR_GDF = 'data/BCICIV_2a_gdf_processed'
DATA_DIR_MATT = 'data/BCICIV_2a_mat'

for subj in [7]:
    print(f"\n{'='*60}")
    print(f"Subject {subj} comparison")
    print('='*60)
    
    # Load GDF data
    gdf_t = io.loadmat(f'{DATA_DIR_GDF}/BCIC_A{subj:02d}_T.mat')
    gdf_e = io.loadmat(f'{DATA_DIR_GDF}/BCIC_A{subj:02d}_E.mat')
    gdf_x_train = gdf_t['x_train'][:, :, :438]
    gdf_y_train = gdf_t['y_train'].ravel()
    gdf_x_test = gdf_e['x_test'][:, :, :438]
    gdf_y_test = gdf_e['y_test'].ravel()
    
    # Load MAtt data
    matt_t = io.loadmat(f'{DATA_DIR_MATT}/BCIC_S{subj:02d}_T.mat')
    matt_e = io.loadmat(f'{DATA_DIR_MATT}/BCIC_S{subj:02d}_E.mat')
    matt_x_train = matt_t['x_train'][:, :, 124:562]
    matt_y_train = matt_t['y_train'].ravel() + 1  # Convert to 1-indexed
    matt_x_test = matt_e['x_test'][:, :, 124:562]
    matt_y_test = matt_e['y_test'].ravel() + 1
    
    print(f"\n  --- Training Data ---")
    print(f"  GDF:  {gdf_x_train.shape}, mean={gdf_x_train.mean():.4f}, std={gdf_x_train.std():.4f}")
    print(f"  MAtt: {matt_x_train.shape}, mean={matt_x_train.mean():.4f}, std={matt_x_train.std():.4f}")
    
    # Per-channel stats
    print(f"\n  Per-channel stats (train):")
    for ch in range(min(5, 22)):
        print(f"    Ch{ch}: GDF mean={gdf_x_train[:, ch, :].mean():.4f} std={gdf_x_train[:, ch, :].std():.4f} | "
              f"MAtt mean={matt_x_train[:, ch, :].mean():.4f} std={matt_x_train[:, ch, :].std():.4f}")
    
    # Class separability (Fisher score)
    print(f"\n  Class separability (Fisher score, avg over channels):")
    for name, x, y in [('GDF train', gdf_x_train, gdf_y_train), 
                         ('MAtt train', matt_x_train, matt_y_train)]:
        fisher_scores = []
        for c in range(22):
            means = []
            vars_ = []
            for cls in range(1, 5):
                cls_data = x[y == cls, c, :].ravel()
                means.append(cls_data.mean())
                vars_.append(cls_data.var())
            if np.mean(vars_) > 0:
                fisher = np.var(means) / np.mean(vars_)
            else:
                fisher = 0
            fisher_scores.append(fisher)
        print(f"    {name}: mean Fisher={np.mean(fisher_scores):.6f} max={np.max(fisher_scores):.6f}")
    
    # Test data stats
    print(f"\n  --- Test Data ---")
    print(f"  GDF:  {gdf_x_test.shape}, mean={gdf_x_test.mean():.4f}, std={gdf_x_test.std():.4f}")
    print(f"  MAtt: {matt_x_test.shape}, mean={matt_x_test.mean():.4f}, std={matt_x_test.std():.4f}")
    
    # Correlation between GDF and MAtt (across shared timepoints)
    n_t = min(gdf_x_train.shape[2], matt_x_train.shape[2])
    flat_gdf = gdf_x_train[:, :, :n_t].ravel()
    flat_matt = matt_x_train[:, :, :n_t].ravel()
    corr = np.corrcoef(flat_gdf, flat_matt)[0, 1]
    print(f"\n  Correlation (GDF vs MAtt, train, {n_t} tp): {corr:.4f}")
    
    # Also check if there's a linear relationship
    # Sample 1000 random points
    idx = np.random.choice(len(flat_gdf), 1000, replace=False)
    from scipy.stats import linregress
    slope, intercept, r_val, p_val, std_err = linregress(flat_gdf[idx], flat_matt[idx])
    print(f"  Linear regression: {slope:.4f} * x + {intercept:.4f}, R={r_val:.4f}")
    
print("\nDone!")
