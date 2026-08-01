import os
import numpy as np
import torch
from torch import softmax
from Metrics.metrics import AverageMeter
from utils.arg_utils import init_rand_seed
from Model.DLSSNet.model_zhengjiao import Net
from DataLoader.GetBci2a import getAllDataloader_paper
from utils.My_loss import reg_loss
import torchmetrics.functional as tf
from tqdm.auto import tqdm
import csv

STATENUM = 23
D_MODEL = 60
EPOCHS = 3000
LR = 0.0002
BATCH_SIZE = 4
DATA_PATH = './data/BCICIV_2a_mat/'
SEED = 42
NUM_CLASS = 4
EVAL_INTERVAL = 100
SUBS = [1, 2, 3, 4, 5, 6, 7, 8, 9]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}, statenum={STATENUM}, seed={SEED}")

all_results = []

for subid in SUBS:
    print(f"\n{'='*50}\nSubject {subid}\n{'='*50}")
    init_rand_seed(SEED)

    trainloader, testloader = getAllDataloader_paper(subject=subid, data_path=DATA_PATH, bs=BATCH_SIZE)

    model = Net(num_channels=22, len_window=16, d_model=D_MODEL,
                frame_stride=1, num_frame=438, num_head=1,
                encoder_num_layers=1, low_p=0.5, dropout=0.5,
                transformerparwiseforward_dimrat=1,
                statenum=STATENUM, num_class=NUM_CLASS).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.5, 0.999))
    loss_f = torch.nn.CrossEntropyLoss()
    loss_fn = torch.nn.MSELoss()
    reg_loss_fn = reg_loss(1)

    log_path = f'training_log_S{subid:02d}_seed{SEED}.csv'
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_acc', 'train_loss', 'test_acc'])

    best_test_acc = 0.0
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_meter = AverageMeter()
        train_acc_meter = AverageMeter()

        for imgs, labels in tqdm(trainloader, desc=f'S{subid} E{epoch}/{EPOCHS}'):
            imgs, labels = imgs.to(device), labels.to(device)
            all_att, predicted, dec_x, y, states, _, _, _, _ = model(imgs)
            cls_loss = loss_f(predicted, labels)
            dec_loss = loss_fn(dec_x, y)
            reg = reg_loss_fn(weight=states)
            loss = cls_loss + dec_loss + reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            predicted = softmax(predicted, dim=-1)
            acc = tf.accuracy(predicted.data, labels, task='multiclass', num_classes=NUM_CLASS, average='micro')
            train_loss_meter.update(loss.item(), imgs.size(0))
            train_acc_meter.update(acc.item(), imgs.size(0))

        test_acc_at_epoch = 0.0
        if epoch % EVAL_INTERVAL == 0 or epoch == 1 or epoch == EPOCHS:
            model.eval()
            test_meter = AverageMeter()
            with torch.no_grad():
                for imgs, labels in testloader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    all_att, predicted, dec_x, y, states, _, _, _, _ = model(imgs)
                    predicted = softmax(predicted, dim=-1)
                    acc = tf.accuracy(predicted.data, labels, task='multiclass', num_classes=NUM_CLASS, average='micro')
                    test_meter.update(acc.item(), imgs.size(0))
            test_acc_at_epoch = test_meter.avg
            if test_acc_at_epoch > best_test_acc:
                best_test_acc = test_acc_at_epoch
                best_epoch = epoch

        if epoch % EVAL_INTERVAL == 0 or epoch == 1:
            print(f"  train_acc={train_acc_meter.avg:.4f} test_acc={test_acc_at_epoch:.4f} best={best_test_acc:.4f}@{best_epoch}")

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, train_acc_meter.avg, train_loss_meter.avg, test_acc_at_epoch])

    # Final test
    model.eval()
    final_meter = AverageMeter()
    with torch.no_grad():
        for imgs, labels in testloader:
            imgs, labels = imgs.to(device), labels.to(device)
            all_att, predicted, dec_x, y, states, _, _, _, _ = model(imgs)
            predicted = softmax(predicted, dim=-1)
            acc = tf.accuracy(predicted.data, labels, task='multiclass', num_classes=NUM_CLASS, average='micro')
            final_meter.update(acc.item(), imgs.size(0))

    print(f"\n>>> S{subid}: Final={final_meter.avg:.4f}  Best={best_test_acc:.4f}@{best_epoch}")
    all_results.append([subid, final_meter.avg, best_test_acc, best_epoch])

# Summary
summary_path = 'oracle_summary.txt'
with open(summary_path, 'w') as f:
    f.write(f"statenum={STATENUM}, seed={SEED}, d_model={D_MODEL}, epochs={EPOCHS}, lr={LR}, bs={BATCH_SIZE}\n\n")
    f.write(f"{'Subj':>5} {'Final Acc':>10} {'Best Acc':>9} {'Best Ep':>8}\n")
    f.write("-" * 35 + "\n")
    for subid, final, best, ep in all_results:
        f.write(f"{subid:5d} {final:9.4f} {best:9.4f} {ep:8d}\n")
    f.write("-" * 35 + "\n")
    finals = [r[1] for r in all_results]
    bests = [r[2] for r in all_results]
    f.write(f"\nFinal Acc - Mean: {np.mean(finals):.4f} Std: {np.std(finals):.4f}\n")
    f.write(f"Best Acc  - Mean: {np.mean(bests):.4f} Std: {np.std(bests):.4f}\n")
    f.write(f"\nPaper Avg: 0.7851\n")
    for subid, _, best, _ in all_results:
        paper_s = {1: 0.8576, 2: 0.6181, 3: 0.9236, 4: 0.7188, 5: 0.7014, 6: 0.5729, 7: 0.9340, 8: 0.8819, 9: 0.8576}
        print(f"S{subid}: our_best={best:.4f} paper={paper_s[subid]:.4f} gap={paper_s[subid]-best:.4f}")

print(f"\nResults saved to {summary_path}")
