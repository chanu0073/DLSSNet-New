"""Test DLSSNet with Cropped Training (from Deep ConvNet / Schirrmeister 2017)."""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
import numpy as np
import torch.utils.data as Data
from scipy import io

sys.path.insert(0, '.')
from Model.DLSSNet.model_zhengjiao import Net
from Model.DLSSNet.args_multiStatenumzjBCIsingletrain_val import data_config as args

def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def split_train_valid_set(x_train, y_train, ratio):
    s = y_train.argsort()
    x_train = x_train[s]
    y_train = y_train[s]
    cL = int(len(x_train) / 4)
    vL = int(cL // ratio)
    x_train_p, y_train_p = [], []
    x_valid_p, y_valid_p = [], []
    for i in range(4):
        x_train_p.append(x_train[i*cL : (i+1)*cL - vL])
        y_train_p.append(y_train[i*cL : (i+1)*cL - vL])
        x_valid_p.append(x_train[(i+1)*cL - vL : (i+1)*cL])
        y_valid_p.append(y_train[(i+1)*cL - vL : (i+1)*cL])
    return torch.cat(x_train_p), torch.cat(y_train_p), torch.cat(x_valid_p), torch.cat(y_valid_p)

def extract_crops(x, trial_ids, y, crop_len, stride):
    """Extract overlapping crops from trials. Returns crops, trial_ids, labels."""
    T = x.shape[-1]
    crops_list, tid_list, y_list = [], [], []
    for t in range(0, T - crop_len + 1, stride):
        crops_list.append(x[:, :, t:t+crop_len])
        tid_list.append(trial_ids)
        y_list.append(y)
    crops = torch.cat(crops_list, dim=0)
    tids = torch.cat(tid_list, dim=0)
    ys = torch.cat(y_list, dim=0)
    return crops, tids, ys

def get_cropped_loaders(subject, data_path, bs, ratio=8, crop_len=220, stride=18):
    train = io.loadmat(os.path.join(data_path, f'BCIC_S{subject:02d}_T.mat'))
    test = io.loadmat(os.path.join(data_path, f'BCIC_S{subject:02d}_E.mat'))
    x_t = torch.Tensor(train['x_train'])
    y_t = torch.Tensor(train['y_train']).view(-1)
    x_e = torch.Tensor(test['x_test'])
    y_e = torch.Tensor(test['y_test']).view(-1)
    
    x_t = x_t[:, :, 124:562]
    x_e = x_e[:, :, 124:562]
    
    x_train, y_train, x_valid, y_valid = split_train_valid_set(x_t, y_t, ratio)
    y_train = y_train.long(); y_valid = y_valid.long(); y_e = y_e.long()
    
    # Crop training data
    n_train = len(y_train)
    train_tids = torch.arange(n_train)
    x_train_crops, train_tids_c, y_train_c = extract_crops(x_train, train_tids, y_train, crop_len, stride)
    n_crops = int(len(y_train_c) / n_train)
    print(f"Train: {x_train.shape} -> {x_train_crops.shape} ({n_crops} crops/trial)")
    
    # Crop test data too (for test-time averaging)
    n_test = len(y_e)
    test_tids = torch.arange(n_test)
    x_test_crops, test_tids_c, y_test_c = extract_crops(x_e, test_tids, y_e, crop_len, stride)
    print(f"Test:  {x_e.shape} -> {x_test_crops.shape} ({n_crops} crops/trial)")
    
    train_loader = Data.DataLoader(Data.TensorDataset(x_train_crops, y_train_c), batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = Data.DataLoader(Data.TensorDataset(x_valid[:, :, :crop_len], y_valid), batch_size=2, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = Data.DataLoader(Data.TensorDataset(x_test_crops, y_test_c, test_tids_c), batch_size=2, shuffle=False, num_workers=0, pin_memory=True)
    
    return train_loader, val_loader, test_loader, n_test, n_crops, y_e

subj, bs = 7, args.batch_size

for crop_len, stride in [(220, 18), (293, 50), (366, 72)]:
    print(f"\n{'='*60}")
    print(f"DLSSNet S07 — Cropped Training (crop={crop_len}, stride={stride})")
    print(f"{'='*60}")
    
    seed_all(42)
    trainloader, validloader, testloader, n_test, n_crops, y_test_labels = get_cropped_loaders(subj, args.data_path, bs, crop_len=crop_len, stride=stride)
    
    for state_num in [64]:
        print(f"\n  statenum={state_num}")
        
        model = Net(
            num_channels=args.num_channel, len_window=args.len_window,
            d_model=args.d_model, frame_stride=args.frame_stride,
            num_frame=crop_len,  # Use crop length as num_frame
            num_head=args.num_head, encoder_num_layers=args.encoder_num_layers,
            low_p=args.low_p, dropout=args.dropout,
            transformerparwiseforward_dimrat=args.transformerparwiseforward_dimrat,
            statenum=state_num, num_class=args.num_class
        )
        model = model.cuda() if torch.cuda.is_available() else model
        device = next(model.parameters()).device
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.epochs], gamma=0.5)
        loss_f = torch.nn.CrossEntropyLoss()
        loss_fn = torch.nn.MSELoss()
        
        best_val_acc, test_acc_at_best = 0, 0
        for epoch in range(args.epochs):
            model.train()
            for x, y in trainloader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                all_att, out, dec_x, embeded_x, basis, Pooled_x, Encoded_x, scaler, scores = model(x)
                loss = args.dec_loss_alpha * loss_f(out, y) + args.reg_factor * loss_fn(dec_x, embeded_x[:, :, :dec_x.shape[-1]])
                loss.backward()
                optimizer.step()
            scheduler.step()
            
            if (epoch + 1) % 500 == 0 or epoch == 0:
                model.eval()
                v_correct, v_total = 0, 0
                with torch.no_grad():
                    for x, y in validloader:
                        x, y = x.to(device), y.to(device)
                        _, out, _, _, _, _, _, _, _ = model(x)
                        v_total += y.size(0)
                        v_correct += out.max(1)[1].eq(y).sum().item()
                val_acc = 100.0 * v_correct / v_total
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    # Test: average crop predictions per trial
                    t_correct, t_total = 0, 0
                    with torch.no_grad():
                        trial_scores = [[] for _ in range(n_test)]
                        for x, y, tids in testloader:
                            x, y = x.to(device), y.to(device)
                            _, out, _, _, _, _, _, _, _ = model(x)
                            for i in range(len(tids)):
                                trial_scores[tids[i].item()].append(out[i].cpu())
                        for tid in range(n_test):
                            avg_score = torch.stack(trial_scores[tid]).mean(dim=0)
                            pred = avg_score.argmax()
                            if pred.item() == y_test_labels[tid].item():
                                t_correct += 1
                            t_total += 1
                    test_acc_at_best = 100.0 * t_correct / t_total
                    print(f"    E{epoch+1:4d} | Val={val_acc:.2f}% | Test={test_acc_at_best:.2f}%")
        
        print(f"  >> crop={crop_len}, stride={stride}: Best Test={test_acc_at_best:.2f}%")

print("\nDone.")
