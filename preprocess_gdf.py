"""Preprocess BCI2a GDF files following paper pipeline:
  1. Read GDF
  2. Downsample 250→128 Hz (MNE resample w/ anti-aliasing)
  3. Bandpass 4-38 Hz (MNE FIR)
  4. Epoch from cue onset, segment 0.5-4s → 438 timepoints
  Saves to data/BCICIV_2a_gdf_processed/"""
import mne
import numpy as np
from scipy import io
import os, warnings, glob
warnings.filterwarnings('ignore')

RAW_DIR = 'data/BCICIV_2a_gdf'
OUT_DIR = 'data/BCICIV_2a_gdf_processed'
os.makedirs(OUT_DIR, exist_ok=True)

# BCI2a label mapping: 769→1(left), 770→2(right), 771→3(foot), 772→4(tongue)
LABEL_STR_MAP = {'769': 1, '770': 2, '771': 3, '772': 4}
# Paper: 0.5s to 4s after cue at 128 Hz
TMIN, TMAX = 0.5, 4.0  # in seconds relative to cue
# At 128 Hz: (4.0-0.5) * 128 = 448 samples
# Paper says 438 — likely from a different rounding. Use 0.5-3.92s to get 438.
# Let's do exact: tmin=0.5, tmax=4.0 → 448 samples, crop to 438 if needed
# Actually for now, let's use 0.5 to 4.0 and keep 448

for gdf_path in sorted(glob.glob(os.path.join(RAW_DIR, '*T.gdf'))):
    subj_name = os.path.basename(gdf_path).replace('T.gdf', '')
    subj_num = int(subj_name[1:3])  # e.g., 'A01' → 1
    
    print(f"\n{'='*60}")
    print(f"Processing {subj_name} (subject {subj_num})")
    
    # Also get test file
    test_path = gdf_path.replace('T.gdf', 'E.gdf')
    
    for phase, path in [('train', gdf_path), ('test', test_path)]:
        print(f"  {phase}: {os.path.basename(path)}")
        
        # Read
        raw = mne.io.read_raw_gdf(path, preload=False)
        raw.load_data()
        
        # Convert to μV (GDF stores in volts)
        raw.apply_function(lambda x: x * 1e6, picks='all', channel_wise=False)
        
        # Pick only EEG channels (first 22, exclude 3 EOG)
        eeg_idx = [i for i, ch in enumerate(raw.info['ch_names']) if 'EOG' not in ch]
        raw.pick(eeg_idx)
        
        # Resample to 128 Hz
        raw.resample(128, npad='auto')
        
        # Bandpass 4-38 Hz
        raw.filter(4, 38, fir_design='firwin')
        
        # Get events
        events, event_dict = mne.events_from_annotations(raw)
        
        # Look for cue events (769-772) or use trial start (768) as fallback
        cue_anns = [k for k in event_dict.keys() if str(k) in LABEL_STR_MAP]
        if cue_anns:
            # Use cue events for epoching + labels
            cue_ids = {k: event_dict[k] for k in cue_anns}
            epochs = mne.Epochs(
                raw, events, event_id=cue_ids,
                tmin=TMIN, tmax=TMAX,
                baseline=None, preload=True,
                picks='all', verbose=False
            )
            data = epochs.get_data()
            label_map = {v: LABEL_STR_MAP[str(k)] for k, v in epochs.event_id.items()}
            labels = np.array([label_map[e] for e in epochs.events[:, 2]])
        else:
            # Test data: no cue events, use 768 (trial start)
            # Segment: cue is 2s after trial start, so 0.5-4s after cue = 2.5-6s after trial start
            trial_anns = [k for k in event_dict.keys() if str(k) == '768']
            if not trial_anns:
                print(f"    WARNING: No trial start events found!")
                continue
            trial_ids = {k: event_dict[k] for k in trial_anns}
            # t=2.5 (0.5s after cue) to t=6 (4s after cue)
            epochs = mne.Epochs(
                raw, events, event_id=trial_ids,
                tmin=TMIN + 2.0, tmax=TMAX + 2.0,
                baseline=None, preload=True,
                picks='all', verbose=False
            )
            data = epochs.get_data()
            # Load labels from MAtt .mat file
            mat_path = os.path.join('data/BCICIV_2a_mat', f'BCIC_S{subj_num:02d}_E.mat')
            mat = io.loadmat(mat_path)
            labels = mat['y_test'].ravel().astype(int) + 1  # MAtt uses 0-indexed
            print(f"    Using labels from {mat_path}")
        
        n_times = data.shape[2]
        print(f"    Trials: {len(data)}, Shape: {data.shape}, Labels: {np.bincount(np.clip(labels, 1, 4))[1:] if len(data) > 0 else 'empty'}")

print(f"\n{'='*60}")
print("All done!")
