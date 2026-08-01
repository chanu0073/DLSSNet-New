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
DATA_PATH = './data/BCICIV_2a_mat/'
BATCH_SIZES = [4, 16, 32, 64]
SEED = 42
NUM_CLASS = 4
EVAL_INTERVAL = 100

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
print(f"Subject: {SUBJECT}, statenum: {STATENUM}, seed: {SEED}, epochs: {EPOCHS}\n")

results = []

for bs in BATCH_SIZES:
    print(f"\n========== Batch Size {bs} ==========")
    init_rand_seed(SEED)

    trainloader, testloader = getAllDataloader_paper(subject=SUBJECT, data_path=DATA_PATH, bs=bs)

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

    log_path = f'training_log_bs{bs}.csv'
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
                torch.save(model.state_dict(), f'best_model_bs{bs}.pth')

            print(f"  Epoch {epoch}: train_acc={train_acc_meter.avg:.4f}, train_loss={train_loss_meter.avg:.4f}, test_acc={test_acc_at_epoch:.4f}")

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

    final_acc = final_meter.avg
    print(f"\n>>> BS {bs}: Final Test Acc = {final_acc:.4f} ({final_acc*100:.2f}%)")
    print(f">>> BS {bs}: Best Test Acc  = {best_test_acc:.4f} ({best_test_acc*100:.2f}%) at epoch {best_epoch}")

    results.append([bs, final_acc, best_test_acc, best_epoch])

summary_path = 'batch_size_test_summary.txt'
with open(summary_path, 'w') as f:
    f.write(f"Subject: {SUBJECT}, statenum: {STATENUM}, d_model: {D_MODEL}, seed: {SEED}, epochs: {EPOCHS}\n")
    f.write(f"lr: {LR}\n\n")
    f.write(f"{'BatchSz':>8} {'Final Acc':>10} {'Best Acc':>9} {'Best Epoch':>11}\n")
    f.write("-" * 42 + "\n")
    for bs, final_acc, best_acc, best_epoch in results:
        f.write(f"{bs:8d} {final_acc:9.4f} {best_acc:9.4f} {best_epoch:8d}\n")
    f.write("-" * 42 + "\n")
    f.write(f"\nPaper's reported S07: 0.9340\n")

print(f"\nResults saved to {summary_path}")
