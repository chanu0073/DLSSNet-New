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
SEEDS = [40, 42, 123]
NUM_CLASS = 4
EVAL_INTERVAL = 100
SUBS = [4, 6]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}, statenum={STATENUM}")

all_results = []

for subid in SUBS:
    for seed in SEEDS:
        print(f"\n{'='*50}\nSubject {subid}, seed {seed}\n{'='*50}")
        init_rand_seed(seed)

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

        log_path = f'training_log_S{subid:02d}_seed{seed}.csv'
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'train_acc', 'train_loss', 'test_acc'])

        best_test_acc = 0.0
        best_epoch = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            train_loss_meter = AverageMeter()
            train_acc_meter = AverageMeter()

            for imgs, labels in tqdm(trainloader, desc=f'S{subid} S{seed} E{epoch}/{EPOCHS}'):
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

        model.eval()
        final_meter = AverageMeter()
        with torch.no_grad():
            for imgs, labels in testloader:
                imgs, labels = imgs.to(device), labels.to(device)
                all_att, predicted, dec_x, y, states, _, _, _, _ = model(imgs)
                predicted = softmax(predicted, dim=-1)
                acc = tf.accuracy(predicted.data, labels, task='multiclass', num_classes=NUM_CLASS, average='micro')
                final_meter.update(acc.item(), imgs.size(0))

        print(f"\n>>> S{subid} seed {seed}: Final={final_meter.avg:.4f}  Best={best_test_acc:.4f}@{best_epoch}")
        all_results.append([subid, seed, final_meter.avg, best_test_acc, best_epoch])

summary_path = 'sub4_6_seedtest_summary.txt'
with open(summary_path, 'w') as f:
    f.write(f"statenum={STATENUM}, d_model={D_MODEL}, epochs={EPOCHS}, lr={LR}, bs={BATCH_SIZE}\n\n")
    f.write(f"{'Subj':>5} {'Seed':>6} {'Final Acc':>10} {'Best Acc':>9} {'Best Ep':>8}\n")
    f.write("-" * 42 + "\n")
    for subid, seed, final, best, ep in all_results:
        f.write(f"{subid:5d} {seed:6d} {final:9.4f} {best:9.4f} {ep:8d}\n")
    f.write("-" * 42 + "\n")
paper = {4: 0.7188, 6: 0.5729}
for subid in SUBS:
    sub_seeds = [r for r in all_results if r[0] == subid]
    best_of_best = max(r[3] for r in sub_seeds)
    print(f"S{subid}: best across seeds={best_of_best:.4f} paper={paper[subid]:.4f} gap={paper[subid]-best_of_best:.4f}")

print(f"\nResults saved to {summary_path}")
