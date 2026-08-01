import os
import numpy as np
import torch
from torch import softmax
from torch.utils.tensorboard import SummaryWriter

from Model.DLSSNet.model_zhengjiao import Net
from DataLoader.GetBci2a import getAllDataloader_paper
from Metrics.metrics import AverageMeter
from utils.arg_utils import init_rand_seed
from utils.My_loss import reg_loss
import torchmetrics.functional as tf
from tqdm.auto import tqdm
import csv

SUBJECT = 7
STATENUM = 23
D_MODEL = 60
EPOCHS = 3000
LR = 0.0002
BATCH_SIZE = 4
DATA_PATH = './data/BCICIV_2a_mat/'
SEEDS = [40, 42, 123]
NUM_CLASS = 4
EVAL_INTERVAL = 100

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

trainloader, testloader = getAllDataloader_paper(subject=SUBJECT, data_path=DATA_PATH, bs=BATCH_SIZE)

results = []

for seed in SEEDS:
    print(f"\n========== Seed {seed} ==========")
    init_rand_seed(seed)

    model = Net(num_channels=22, len_window=16, d_model=D_MODEL,
                frame_stride=1, num_frame=438, num_head=1,
                encoder_num_layers=1, low_p=0.5, dropout=0.5,
                transformerparwiseforward_dimrat=1,
                statenum=STATENUM, num_class=NUM_CLASS).to(device)

    total_params = sum(p.nelement() for p in model.parameters())
    print(f"Parameters: {total_params / 1e6:.2f}M")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.5, 0.999))
    loss_f = torch.nn.CrossEntropyLoss()
    loss_fn = torch.nn.MSELoss()
    reg_loss_fn = reg_loss(1)

    log_path = f'training_log_seed{seed}.csv'
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_acc', 'train_loss', 'test_acc'])

    best_test_acc = 0.0
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_meter = AverageMeter()
        train_acc_meter = AverageMeter()

        for imgs, labels in tqdm(trainloader, desc=f'Epoch {epoch}/{EPOCHS}'):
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
        if epoch % EVAL_INTERVAL == 0 or epoch == 1:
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
                torch.save(model.state_dict(), f'best_model_seed{seed}.pth')

            print(f"  Epoch {epoch}: train_acc={train_acc_meter.avg:.4f}, train_loss={train_loss_meter.avg:.4f}, test_acc={test_acc_at_epoch:.4f}")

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

    final_acc = final_meter.avg
    print(f"\n>>> Seed {seed}: Final Test Acc = {final_acc:.4f} ({final_acc*100:.2f}%)")
    print(f">>> Seed {seed}: Best Test Acc  = {best_test_acc:.4f} ({best_test_acc*100:.2f}%) at epoch {best_epoch}")

    results.append([seed, final_acc, best_test_acc, best_epoch])

# Write summary
summary_path = 'seed_test_summary.txt'
with open(summary_path, 'w') as f:
    f.write(f"Subject: {SUBJECT}, statenum: {STATENUM}, d_model: {D_MODEL}, epochs: {EPOCHS}\n")
    f.write(f"lr: {LR}, batch_size: {BATCH_SIZE}\n\n")
    f.write(f"{'Seed':>6} {'Final Acc':>10} {'Best Acc':>9} {'Best Epoch':>11}\n")
    f.write("-" * 40 + "\n")
    for seed, final_acc, best_acc, best_epoch in results:
        f.write(f"{seed:6d} {final_acc:9.4f} {best_acc:9.4f} {best_epoch:8d}\n")
    f.write("-" * 40 + "\n")
    finals = [r[1] for r in results]
    bests = [r[2] for r in results]
    f.write(f"\nFinal Acc  - Mean: {np.mean(finals):.4f}, Std: {np.std(finals):.4f}\n")
    f.write(f"Best Acc   - Mean: {np.mean(bests):.4f}, Std: {np.std(bests):.4f}\n")
    f.write(f"Paper's reported S07: 0.9340\n")

print(f"\nResults saved to {summary_path}")
