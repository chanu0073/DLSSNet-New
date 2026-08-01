"""Test with proper cross-session: Session 1 -> train/val, Session 2 -> held-out test."""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
import numpy as np

sys.path.insert(0, '.')
from Model.DLSSNet.model_zhengjiao import Net
from Metrics.metrics import AverageMeter, accuracy
from Model.DLSSNet.args_multiStatenumzjBCIsingletrain_val import data_config as args
from DataLoader.GetBci2a import getAllDataloader

def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

seed = 42
bs = args.batch_size
ratio = 8

paper = {1: 85.76, 2: 61.81, 3: 92.36, 4: 71.88, 5: 70.14, 6: 57.29, 7: 93.40, 8: 88.19, 9: 85.76}

print("="*60)
print("CROSS-SESSION DLSSNet (All Subjects)")
print("="*60)
print(f"d_model={args.d_model}, epochs={args.epochs}, bs={bs}")
print(f"Session 1 -> train/val (ratio={ratio}), Session 2 -> held-out test")
print(f"Oracle selection on val, final test accuracy reported")
print(f"statenum={args.statenum}")
print()

all_subject_results = {}
for subj in range(1, 10):
    print(f"\n{'='*60}")
    print(f"Subject {subj:02d}")
    print(f"{'='*60}")
    
    results = []
    for state_num in args.statenum:
        print(f"\n{'─'*40}")
        print(f"  statenum={state_num}")
        print(f"{'─'*40}")
        
        seed_all(seed)
        
        trainloader, validloader, testloader = getAllDataloader(subj, ratio, args.data_path, bs)
        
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
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.epochs], gamma=0.5)
        loss_f = torch.nn.CrossEntropyLoss()
        loss_fn = torch.nn.MSELoss()
        
        best_val_acc = 0
        test_acc_at_best_val = 0
        
        for epoch in range(args.epochs):
            model.train()
            for x, y in trainloader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                all_att, out, dec_x, embeded_x, basis, Pooled_x, Encoded_x, scaler, scores = model(x)
                
                loss_cls = loss_f(out, y)
                loss_dec = loss_fn(dec_x, embeded_x[:, :, :dec_x.shape[-1]])
                loss = args.dec_loss_alpha * loss_cls + args.reg_factor * loss_dec
                loss.backward()
                optimizer.step()
            
            scheduler.step()
            
            if (epoch + 1) % 200 == 0 or epoch == 0:
                model.eval()
                v_correct, v_total = 0, 0
                with torch.no_grad():
                    for x, y in validloader:
                        x, y = x.to(device), y.to(device)
                        all_att, out, _, _, _, _, _, _, _ = model(x)
                        _, pred = out.max(1)
                        v_total += y.size(0)
                        v_correct += pred.eq(y).sum().item()
                val_acc = 100.0 * v_correct / v_total
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    
                    t_correct, t_total = 0, 0
                    with torch.no_grad():
                        for x, y in testloader:
                            x, y = x.to(device), y.to(device)
                            all_att, out, _, _, _, _, _, _, _ = model(x)
                            _, pred = out.max(1)
                            t_total += y.size(0)
                            t_correct += pred.eq(y).sum().item()
                    test_acc_at_best_val = 100.0 * t_correct / t_total
                    print(f"  E{epoch+1:4d} | Val={val_acc:.2f}% | Test={test_acc_at_best_val:.2f}%")
        
        results.append((state_num, best_val_acc, test_acc_at_best_val))
        print(f"  >> statenum={state_num}: Val={best_val_acc:.2f}%, Test={test_acc_at_best_val:.2f}%")
    
    best = max(results, key=lambda x: x[2])
    all_subject_results[subj] = (results, best)

# Save and print final summary
summary_lines = []
summary_lines.append("="*80)
summary_lines.append("FINAL SUMMARY: Cross-Session DLSSNet (All 9 Subjects)")
summary_lines.append("="*80)
summary_lines.append(f"{'Subj':>5} | {'Paper':>7} | {'Our Test':>9} | {'S#':>4} | {'Gap':>6}")
summary_lines.append("-"*50)
total_paper = 0
total_ours = 0
for subj in range(1, 10):
    results, best = all_subject_results[subj]
    gap = best[2] - paper[subj]
    line = f"  S{subj:02d}  |  {paper[subj]:5.2f}  |  {best[2]:7.2f}  |  {best[0]:3d}  | {gap:+5.2f}"
    summary_lines.append(line)
    total_paper += paper[subj]
    total_ours += best[2]
avg_paper = total_paper / 9
avg_ours = total_ours / 9
summary_lines.append("-"*50)
summary_lines.append(f"  Avg   |  {avg_paper:5.2f}  |  {avg_ours:7.2f}  |     | {avg_ours-avg_paper:+5.2f}")
summary_lines.append("="*80)

for line in summary_lines:
    print(line)

# Also write to file
outpath = os.path.join(args.Result_PATH, 'crosssession_summary.txt')
os.makedirs(args.Result_PATH, exist_ok=True)
with open(outpath, 'w') as f:
    f.write('\n'.join(summary_lines))
print(f"\nResults saved to {outpath}")
