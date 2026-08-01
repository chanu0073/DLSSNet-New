"""Reproduce official DLSSNet training: combine both sessions, 90/10 split, oracle."""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
import numpy as np
from scipy import io
import torch.utils.data as Data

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

def get_combined_loader(subject, data_path, bs, ratio=8):
    """Combine both sessions, stratified train/val split. Matches official code."""
    train = io.loadmat(os.path.join(data_path, f'BCIC_S{subject:02d}_T.mat'))
    test = io.loadmat(os.path.join(data_path, f'BCIC_S{subject:02d}_E.mat'))
    x_t = torch.Tensor(train['x_train'])
    y_t = torch.Tensor(train['y_train']).view(-1)
    x_e = torch.Tensor(test['x_test'])
    y_e = torch.Tensor(test['y_test']).view(-1)
    
    x_all = torch.cat([x_t, x_e], dim=0)
    y_all = torch.cat([y_t, y_e], dim=0)
    
    # Crop to 438 timepoints
    x_all = x_all[:, :, 124:562]
    
    # Stratified split (matches official code's split_train_valid_set)
    s = y_all.argsort()
    x_all = x_all[s]
    y_all = y_all[s]
    
    cL = int(len(x_all) / 4)
    vL = int(cL // ratio)  # 1/ratio of each class goes to validation
    
    x_train_parts, y_train_parts = [], []
    x_valid_parts, y_valid_parts = [], []
    for i in range(4):
        x_train_parts.append(x_all[i*cL : (i+1)*cL - vL])
        y_train_parts.append(y_all[i*cL : (i+1)*cL - vL])
        x_valid_parts.append(x_all[(i+1)*cL - vL : (i+1)*cL])
        y_valid_parts.append(y_all[(i+1)*cL - vL : (i+1)*cL])
    
    x_train = torch.cat(x_train_parts)
    y_train = torch.cat(y_train_parts).long()
    x_valid = torch.cat(x_valid_parts)
    y_valid = torch.cat(y_valid_parts).long()
    
    print(f"x_train: {x_train.shape}, x_valid: {x_valid.shape}")
    
    train_loader = Data.DataLoader(
        Data.TensorDataset(x_train, y_train),
        batch_size=bs, shuffle=True, num_workers=0, pin_memory=True
    )
    valid_loader = Data.DataLoader(
        Data.TensorDataset(x_valid, y_valid),
        batch_size=2, shuffle=False, num_workers=0, pin_memory=True
    )
    return train_loader, valid_loader

# Test on subject 7 with official settings
subj, seed = 7, 42
bs = args.batch_size
data_path = args.data_path

print("="*60)
print(f"OFFICIAL DLSSNet Setting (Subject {subj})")
print("="*60)
print(f"d_model={args.d_model}, epochs={args.epochs}, bs={bs}")
print(f"Combined sessions (576 trials), 90/10 split, Oracle selection")
print(f"statenum={args.statenum}")
print()

results = []
for state_num in args.statenum:
    print(f"\n{'─'*50}")
    print(f"Testing statenum={state_num}")
    print(f"{'─'*50}")
    
    seed_all(seed)
    
    trainloader, validloader = get_combined_loader(subj, data_path, bs)
    
    model = Net(
        num_channels=args.num_channel,
        len_window=args.len_window,
        d_model=args.d_model,
        frame_stride=args.frame_stride,
        num_frame=args.num_frame,
        num_head=args.num_head,
        encoder_num_layers=args.encoder_num_layers,
        low_p=args.low_p,
        dropout=args.dropout,
        transformerparwiseforward_dimrat=args.transformerparwiseforward_dimrat,
        statenum=state_num,
        num_class=args.num_class
    )
    model = model.cuda() if torch.cuda.is_available() else model
    device = next(model.parameters()).device
    print(f"Device: {device}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.epochs], gamma=0.5)
    loss_f = torch.nn.CrossEntropyLoss()
    loss_fn = torch.nn.MSELoss()
    
    best_acc = 0
    for epoch in range(args.epochs):
        model.train()
        for x, y in trainloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            all_att, out, dec_x, embeded_x, basis, Pooled_x, Encoded_x, scaler, scores = model(x)
            
            # Classification loss
            loss_cls = loss_f(out, y)
            
            # Reconstruction loss (decoder)
            loss_dec = loss_fn(dec_x, embeded_x[:, :, :dec_x.shape[-1]])
            
            # Overall loss
            loss = args.dec_loss_alpha * loss_cls + args.reg_factor * loss_dec
            loss.backward()
            optimizer.step()
        
        scheduler.step()
        
        # Validate
        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for x, y in validloader:
                    x, y = x.to(device), y.to(device)
                    all_att, out, _, _, _, _, _, _, _ = model(x)
                    _, pred = out.max(1)
                    total += y.size(0)
                    correct += pred.eq(y).sum().item()
            acc = 100.0 * correct / total
            if acc > best_acc:
                best_acc = acc
            print(f"  Epoch {epoch+1:4d}/{args.epochs} | Val Acc: {acc:.2f}% | Best: {best_acc:.2f}%")
    
    results.append((state_num, best_acc))
    print(f"  >> statenum={state_num}: Best Val Acc = {best_acc:.2f}%")

print(f"\n{'='*60}")
print("Summary:")
for state_num, acc in results:
    print(f"  statenum={state_num}: {acc:.2f}%")
print(f"  Best: {max(results, key=lambda x: x[1])}")
print(f"  Paper target (S07): 93.40%")
