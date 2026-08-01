import numpy as np
from tqdm.auto import tqdm
import torch
from torch import softmax
from Metrics.metrics import AverageMeter
import torchmetrics.functional as tf
from torch.autograd import Variable
from utils.My_loss import reg_loss
import csv
import os


class trainer:
    def __init__(self, loss_f, loss_fn, model, optimizer, scheduler, writer, config, basis_num=None, sub_id=None):
        self.loss_f = loss_f
        self.loss_fn = loss_fn
        self.reg_loss = reg_loss(config.reg_factor)
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.writer = writer
        self.alpha = config.dec_loss_alpha
        self.basis_num = basis_num
        self.sub_id = sub_id

    def batch_train(self, batch_imgs, batch_labels):
        all_att, predicted, dec_x, y, states, _, _, _, _ = self.model(batch_imgs)
        loss, cls_loss, dec_loss, reg_loss = self.myloss(predicted, batch_labels, dec_x, y, states)
        predicted = softmax(predicted, dim=-1)
        return loss, predicted, cls_loss, dec_loss, reg_loss

    def train_epoch(self, loader, epoch):
        self.model.train()
        tqdm_loader = tqdm(loader)
        losses = AverageMeter()
        top1 = AverageMeter()
        cls_losses = AverageMeter()
        dec_losses = AverageMeter()
        reg_losses = AverageMeter()

        print("\n************Training*************")
        for batch_idx, (imgs, labels) in enumerate(tqdm_loader):
            if self.config.data_augment_inTraining:
                augdata = None
                auglabel = None
                from DataLoader.DataLoader import interaug
                augdata, auglabel = interaug(imgs, labels, self.config)
                augdata = torch.from_numpy(augdata).float()
                auglabel = torch.from_numpy(auglabel).long()
                imgs = torch.cat((imgs, augdata))
                labels = torch.cat((labels, auglabel))

            if len(self.config.gpus) > 0:
                imgs, labels = imgs.cuda(), labels.cuda()

            loss, predicted, cls_loss, dec_loss, reg_loss = self.batch_train(imgs, labels)
            losses.update(loss.item(), imgs.size(0))
            cls_losses.update(cls_loss.item(), imgs.size(0))
            dec_losses.update(dec_loss.item(), imgs.size(0))
            reg_losses.update(reg_loss.item(), imgs.size(0))

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            acc1 = tf.accuracy(predicted.data, labels, task='multiclass', num_classes=self.config.num_class, average='micro')
            top1.update(acc1.item(), imgs.size(0))

            tqdm_loader.set_description('Training: loss:{:.4}/{:.4} lr:{:.8f} acc1:{:.4} clsloss:{:.4}/{:.4} decloss:{:.4}/{:.4} regloss:{:.4}/{:.4}'.
                                        format(loss.item(), losses.avg, self.optimizer.param_groups[0]['lr'], top1.avg, cls_loss.item(), cls_losses.avg, dec_loss.item(), dec_losses.avg, reg_loss.item(), reg_losses.avg))
        return top1.avg, losses.avg, cls_losses.avg, dec_losses.avg, reg_losses.avg

    def test_epoch(self, loader):
        self.model.eval()
        top1 = AverageMeter()

        print("\n************Testing*************")
        for batch_idx, (batch_imgs, batch_labels) in enumerate(loader):
            with torch.no_grad():
                if len(self.config.gpus) > 0:
                    batch_imgs, batch_labels = batch_imgs.cuda(), batch_labels.cuda()
                all_att, predicted, dec_x, y, states, _, _, _, _ = self.model(batch_imgs)
                predicted = softmax(predicted, dim=-1)
                acc1 = tf.accuracy(predicted.data, batch_labels, task='multiclass', num_classes=self.config.num_class, average='micro')
                top1.update(acc1.item(), batch_imgs.size(0))

        return top1.avg

    def myloss(self, predicted, labels, dec_x, y, states):
        cls_loss = self.loss_f(predicted, labels)
        dec_loss = self.loss_fn(dec_x, y)
        reg_loss = self.reg_loss(weight=states)
        loss = cls_loss + self.alpha * dec_loss + reg_loss
        return loss, cls_loss, dec_loss, reg_loss

    def run(self, train_loader, test_loader, model_path):
        start_epoch = 0
        log_path = os.path.join(model_path, 'training_log.csv')

        with open(log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_acc', 'train_loss', 'train_cls_loss', 'train_dec_loss', 'train_reg_loss'])

        for e in range(self.config.epochs):
            e = e + start_epoch + 1
            print("------model:{} basis:{} sub:{} ----Epoch: {}--------".format(self.config.model_name, self.basis_num, self.sub_id, e))

            train_acc, train_loss, train_cls_loss, train_dec_loss, train_reg_loss = self.train_epoch(train_loader, e)

            with open(log_path, 'a', newline='') as f:
                writer_csv = csv.writer(f)
                writer_csv.writerow([e, train_acc, train_loss, train_cls_loss, train_dec_loss, train_reg_loss])

            if self.config.tensorboard:
                self.writer.add_scalar('training loss', train_loss, e)
                self.writer.add_scalar('acc1', train_acc, e)
                self.writer.add_scalar('training cls_loss', train_cls_loss, e)
                self.writer.add_scalar('training dec_loss', train_dec_loss, e)
                self.writer.add_scalar('training reg_loss', train_reg_loss, e)

        test_acc = self.test_epoch(test_loader)
        print('\nTest accuracy: {:.4f}'.format(test_acc))

        self.writer.close()
        return test_acc
