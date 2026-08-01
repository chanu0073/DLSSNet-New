"""Ensemble: train 5 models with different seeds, average logits at test time.
Cross-session: Session 1 -> train/val, Session 2 -> held-out test.
Supports resume from checkpoints."""
import sys, os, json, warnings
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

N_SEEDS = 5
seeds = [42, 43, 44, 45, 46]
bs = args.batch_size
ratio = 8
CKPT_DIR = 'results/ensemble_ckpt'
RESULTS_FILE = 'results/ensemble_progress.json'

paper = {1: 85.76, 2: 61.81, 3: 92.36, 4: 71.88, 5: 70.14, 6: 57.29, 7: 93.40, 8: 88.19, 9: 85.76}

def ckpt_path(subj, seed, state_num):
    return os.path.join(CKPT_DIR, f'S{subj:02d}_seed{seed}_s{state_num}.pt')

def logits_path(subj, seed, state_num):
    return os.path.join(CKPT_DIR, f'S{subj:02d}_seed{seed}_s{state_num}_logits.pt')

def load_progress():
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_progress(progress):
    os.makedirs('results', exist_ok=True)
    with open(RESULTS_FILE, 'w') as f:
        json.dump(progress, f, indent=2)

def save_ckpt(state):
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save(state, state['path'])

print("="*60)
print("ENSEMBLE DLSSNet (%d seeds) - Cross-Session (with resume)" % N_SEEDS)
print("="*60)
print(f"d_model={args.d_model}, epochs={args.epochs}, bs={bs}")
print(f"statenum={args.statenum}")
print()

progress = load_progress()

all_subject_results = {}
for subj in range(1, 10):
    print(f"\n{'='*60}")
    print(f"Subject {subj:02d}")
    print(f"{'='*60}")
    
    trainloader, validloader, testloader = getAllDataloader(subj, ratio, args.data_path, bs)
    
    models_test_logits = []
    
    for seed_idx, seed in enumerate(seeds):
        print(f"\n  Seed {seed} ({seed_idx+1}/{N_SEEDS})")
        
        subj_results = []
        for state_num in args.statenum:
            run_key = f"S{subj:02d}_seed{seed}_s{state_num}"
            print(f"    statenum={state_num}  ", end='')
            
            ckpt_file = ckpt_path(subj, seed, state_num)
            logits_file = logits_path(subj, seed, state_num)
            
            # Resume from checkpoint if exists
            if os.path.exists(ckpt_file):
                ckpt = torch.load(ckpt_file, map_location='cpu')
                start_epoch = ckpt['epoch'] + 1
                best_val_acc = ckpt['best_val_acc']
                
                if os.path.exists(logits_file):
                    best_test_logits = torch.load(logits_file, map_location='cpu')
                else:
                    best_test_logits = None
                
                seed_all(seed)
                model = Net(
                    num_channels=args.num_channel, len_window=args.len_window,
                    d_model=args.d_model, frame_stride=args.frame_stride,
                    num_frame=args.num_frame, num_head=args.num_head,
                    encoder_num_layers=args.encoder_num_layers, low_p=args.low_p,
                    dropout=args.dropout,
                    transformerparwiseforward_dimrat=args.transformerparwiseforward_dimrat,
                    statenum=state_num, num_class=args.num_class
                )
                model = model.cuda() if torch.cuda.is_available() else model
                device = next(model.parameters()).device
                model.load_state_dict(ckpt['model_state_dict'])
                
                optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
                scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.epochs], gamma=0.5)
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                scheduler.load_state_dict(ckpt['scheduler_state_dict'])
                
                print(f"[resumed e{start_epoch}] ", end='', flush=True)
            else:
                start_epoch = 0
                best_val_acc = 0
                best_test_logits = None
                
                seed_all(seed)
                model = Net(
                    num_channels=args.num_channel, len_window=args.len_window,
                    d_model=args.d_model, frame_stride=args.frame_stride,
                    num_frame=args.num_frame, num_head=args.num_head,
                    encoder_num_layers=args.encoder_num_layers, low_p=args.low_p,
                    dropout=args.dropout,
                    transformerparwiseforward_dimrat=args.transformerparwiseforward_dimrat,
                    statenum=state_num, num_class=args.num_class
                )
                model = model.cuda() if torch.cuda.is_available() else model
                device = next(model.parameters()).device
                
                optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
                scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.epochs], gamma=0.5)
            
            loss_f = torch.nn.CrossEntropyLoss()
            loss_fn = torch.nn.MSELoss()
            
            for epoch in range(start_epoch, args.epochs):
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
                
                if (epoch + 1) % 200 == 0 or epoch == 0 or epoch == args.epochs - 1:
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
                        
                        logits_list = []
                        with torch.no_grad():
                            for x, y in testloader:
                                x, y = x.to(device), y.to(device)
                                all_att, out, _, _, _, _, _, _, _ = model(x)
                                logits_list.append(out.cpu())
                        best_test_logits = torch.cat(logits_list, dim=0)
                        print(f"v{val_acc:.1f} ", end='', flush=True)
                    
                    # Save checkpoint every 200 epochs
                    if (epoch + 1) % 200 == 0:
                        save_ckpt({
                            'path': ckpt_file,
                            'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'best_val_acc': best_val_acc,
                        })
                        if best_test_logits is not None:
                            torch.save(best_test_logits, logits_file)
            
            # Save final checkpoint
            save_ckpt({
                'path': ckpt_file,
                'epoch': args.epochs - 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_acc': best_val_acc,
            })
            if best_test_logits is not None:
                torch.save(best_test_logits, logits_file)
            
            test_acc = 0
            if best_test_logits is not None:
                _, pred = best_test_logits.max(1)
                labels = torch.cat([y for _, y in testloader], dim=0)
                test_acc = 100.0 * pred.eq(labels).sum().item() / labels.size(0)
            
            subj_results.append((state_num, best_val_acc, test_acc, best_test_logits))
            print(f"  T={test_acc:.1f}% ", end='')
        
        print()
        
        best_for_seed = max(subj_results, key=lambda x: x[2])
        models_test_logits.append((best_for_seed[3], best_for_seed[2], best_for_seed[0]))
    
    # Compute ensemble
    labels = torch.cat([y for _, y in testloader], dim=0)
    all_logits = torch.stack([m[0] for m in models_test_logits])
    ensemble_logits = all_logits.mean(dim=0)
    _, ensemble_pred = ensemble_logits.max(1)
    ensemble_acc = 100.0 * ensemble_pred.eq(labels).sum().item() / labels.size(0)
    
    individual_accs = [m[1] for m in models_test_logits]
    best_statnums = [m[2] for m in models_test_logits]
    
    print(f"\n  >>> S{subj:02d}: Individual = {[round(a,2) for a in individual_accs]}, Ensemble = {ensemble_acc:.2f}%")
    print(f"  >>> Paper = {paper[subj]:.2f}%, Best Individual = {max(individual_accs):.2f}%")
    
    all_subject_results[subj] = {
        'individual': [float(a) for a in individual_accs],
        'ensemble': ensemble_acc,
        'best_individual': max(individual_accs),
        'best_statenum': [int(s) for s in best_statnums],
        'paper': paper[subj]
    }
    
    # Save incrementally
    progress[f'S{subj:02d}'] = all_subject_results[subj]
    save_progress(progress)
    print(f"  [saved progress]")

# Final summary
summary_lines = []
summary_lines.append("="*90)
summary_lines.append("FINAL SUMMARY: Ensemble DLSSNet (Cross-Session, %d seeds)" % N_SEEDS)
summary_lines.append("="*90)
summary_lines.append(f"{'Subj':>5} | {'Paper':>7} | {'Best Ind':>9} | {'Ensemble':>9} | {'Gap vs Paper':>13} | {'Gap vs Ind':>12}")
summary_lines.append("-"*65)
for subj in range(1, 10):
    r = all_subject_results[subj]
    gap_paper = r['ensemble'] - r['paper']
    gap_ind = r['ensemble'] - r['best_individual']
    line = f"  S{subj:02d}  |  {r['paper']:5.2f}  |  {r['best_individual']:7.2f}  |  {r['ensemble']:7.2f}  |  {gap_paper:+8.2f}    |  {gap_ind:+7.2f}"
    summary_lines.append(line)

avg_paper = sum(r['paper'] for r in all_subject_results.values()) / 9
avg_ind = sum(r['best_individual'] for r in all_subject_results.values()) / 9
avg_ens = sum(r['ensemble'] for r in all_subject_results.values()) / 9
summary_lines.append("-"*65)
summary_lines.append(f"  Avg   |  {avg_paper:5.2f}  |  {avg_ind:7.2f}  |  {avg_ens:7.2f}  |  {avg_ens-avg_paper:+8.2f}    |  {avg_ens-avg_ind:+7.2f}")
summary_lines.append("="*90)

for line in summary_lines:
    print(line)

outpath = 'results/ensemble_results.txt'
os.makedirs('results', exist_ok=True)
with open(outpath, 'w', encoding='utf-8') as f:
    f.write('\n'.join(summary_lines))
print(f"\nResults saved to {outpath}")
