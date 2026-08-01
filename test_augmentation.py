"""Test DLSSNet with S&R data augmentation (from EEG Conformer)."""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
import numpy as np
import torch.utils.data as Data
from scipy import io

sys.path.insert(0, '.')
from Model.DLSSNet.model_zhengjiao import Net
from Metrics.metrics import AverageMeter, accuracy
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

class SRAugmentedDataset(Data.Dataset):
    """Segmentation & Reconstruction augmentation (EEG Conformer)."""
    def __init__(self, x, y, num_segments=6, augment=True):
        self.x = x  # (N, C, T)
        self.y = y  # (N,)
        self.num_segments = num_segments
        self.augment = augment
        self.T = x.shape[-1]
        self.seg_len = self.T // num_segments
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        if not self.augment:
            return self.x[idx], self.y[idx]
        
        # S&R: split trial into segments, randomly recombine from same class
        label = self.y[idx]
        same_class_idx = (self.y == label).nonzero(as_tuple=True)[0]
        
        segments = []
        for s in range(self.num_segments):
            src_idx = same_class_idx[np.random.randint(len(same_class_idx))]
            start = s * self.seg_len
            end = start + self.seg_len if s < self.num_segments - 1 else self.T
            segments.append(self.x[src_idx, :, start:end])
        
        augmented = torch.cat(segments, dim=-1)
        return augmented, label

def get_crosssession_loaders(subject, data_path, bs, ratio=8, augment=True, num_seg=6):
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
    
    print(f"Train: {x_train.shape}, Val: {x_valid.shape}, Test: {x_e.shape}")
    
    train_dataset = SRAugmentedDataset(x_train, y_train, num_seg, augment)
    train_loader = Data.DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = Data.DataLoader(Data.TensorDataset(x_valid, y_valid), batch_size=2, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = Data.DataLoader(Data.TensorDataset(x_e, y_e), batch_size=2, shuffle=False, num_workers=0, pin_memory=True)
    
    return train_loader, val_loader, test_loader

subj = 7
bs = args.batch_size
ratio = 8

# Compare with and without augmentation
for use_aug, label in [(False, "No Aug"), (True, "S&R Aug (N=6)")]:
    print(f"\n{'='*60}")
    print(f"DLSSNet S07 — {label}")
    print(f"{'='*60}")
    
    seed_all(42)
    trainloader, validloader, testloader = get_crosssession_loaders(subj, args.data_path, bs, ratio, augment=use_aug)
    
    for state_num in [64]:  # Use best statenum from cross-session test
        print(f"\n  statenum={state_num}")
        
        model = Net(
            num_channels=args.num_channel, len_window=args.len_window,
            d_model=args.d_model, frame_stride=args.frame_stride,
            num_frame=args.num_frame, num_head=args.num_head,
            encoder_num_layers=args.encoder_num_layers, low_p=args.low_p,
            dropout=args.dropout, transformerparwiseforward_dimrat=args.transformerparwiseforward_dimrat,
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
                    t_correct, t_total = 0, 0
                    with torch.no_grad():
                        for x, y in testloader:
                            x, y = x.to(device), y.to(device)
                            _, out, _, _, _, _, _, _, _ = model(x)
                            t_total += y.size(0)
                            t_correct += out.max(1)[1].eq(y).sum().item()
                    test_acc_at_best = 100.0 * t_correct / t_total
                    print(f"    E{epoch+1:4d} | Val={val_acc:.2f}% | Test={test_acc_at_best:.2f}%")
        
        print(f"  >> statenum={state_num}: Best Val={best_val_acc:.2f}%, Test={test_acc_at_best:.2f}%")

print("\nDone.")
