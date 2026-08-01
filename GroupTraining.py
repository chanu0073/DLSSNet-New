import os
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from Model.DLSSNet.args_multiStatenumzjBCIsingletrain_val import data_config
from DataLoader.GetBci2a import getAllDataloader_paper
from Metrics.metrics import AverageMeter
from Model.DLSSNet.model_zhengjiao import Net
from utils.arg_utils import *
from Trainer.trainermodel_paper import trainer
import gc

if __name__ == '__main__':
    subs = data_config.subs
    subs = np.setdiff1d(subs, data_config.bad_subs)
    subs_ran = subs

    All_ACC = AverageMeter()

    torch.cuda.set_device(data_config.gpus[0])
    if data_config.rand_seed > 0:
        init_rand_seed(data_config.rand_seed)
    configFilepath = data_config.Result_PATH + '/data_config_summary.txt'
    with open(configFilepath, 'w') as f:
        f.write("***********- data_config Parameters -*************\n")
        for key, value in vars(data_config).items():
            f.write(f"{key}: {value}\n")
        f.write("***********- End of data_config Parameters -*************\n")

    All_summary = []
    All_summary_acc = []

    for subid in subs_ran:
        print("***********- READ DATA and processing -*************")

        trainloader, testloader = getAllDataloader_paper(subject=subid,
                                                         data_path=data_config.data_path,
                                                         bs=data_config.batch_size)

        print("***********- setup The Experiment-*************")
        sub_basis_test_acc = np.zeros([len(data_config.statenum), 2], dtype=float)

        sub_log_dir = os.path.join(data_config.LOG_Dir, "subject" + str(subid).zfill(2))
        if not os.path.exists(sub_log_dir):
            os.makedirs(sub_log_dir)
        sub_All_writer = SummaryWriter(log_dir=sub_log_dir)

        for iter_state in range(len(data_config.statenum)):
            model = None
            state_num = data_config.statenum[iter_state]

            log_dir = os.path.join(data_config.LOG_Dir, "subject" + str(subid).zfill(2), "State_num" + str(state_num).zfill(2))
            if not os.path.exists(log_dir):
                os.makedirs(log_dir)
            model_path = os.path.join(data_config.MODEL_PATH, "subject" + str(subid).zfill(2), "State_num" + str(state_num).zfill(2))
            if not os.path.exists(model_path):
                os.makedirs(model_path)

            writer = SummaryWriter(log_dir=log_dir)
            print("***********- loading model -*************")
            model = Net(num_channels=data_config.num_channel,
                        len_window=data_config.len_window,
                        d_model=data_config.d_model,
                        frame_stride=data_config.frame_stride,
                        num_frame=data_config.num_frame,
                        num_head=data_config.num_head,
                        encoder_num_layers=data_config.encoder_num_layers,
                        low_p=data_config.low_p,
                        dropout=data_config.dropout,
                        transformerparwiseforward_dimrat=data_config.transformerparwiseforward_dimrat,
                        statenum=state_num,
                        num_class=data_config.num_class)

            model = model.cuda()
            model_total_para = sum([param.nelement() for param in model.parameters()])
            print("Number of parameter: %.2fM" % (model_total_para / 1e6))

            optimizer = eval(data_config.optimizer)(model.parameters(), **data_config.optimizer_parm)
            scheduler = eval(data_config.scheduler)(optimizer, **data_config.scheduler_parm)
            loss_f = eval(data_config.loss_f)()
            loss_fn = eval(data_config.loss_fn)()

            Trainer = trainer(loss_f, loss_fn, model, optimizer, scheduler, config=data_config,
                              writer=writer, basis_num=state_num, sub_id=subid)

            test_acc = Trainer.run(trainloader, testloader, model_path)

            sub_basis_test_acc[iter_state] = [state_num, test_acc]

            sub_All_writer.add_scalar(tag='Sub' + str(subid) + '_numbasis_test_acc',
                                      scalar_value=test_acc, global_step=iter_state)

            Sub_state_Result_FilePath = log_dir + 'result_Summary.txt'
            with open(Sub_state_Result_FilePath, 'w') as f:
                f.write(str(subid) + ':' + str(state_num) + '\n')
                f.write("Number of parameter: %.2fM \n" % (model_total_para / 1e6))
                f.write("***********- Test accuracy -*************\n")
                f.write(str(test_acc) + "\n")

        z = np.argsort(-sub_basis_test_acc[:, 1])
        sub_basis_test_acc_sorted = sub_basis_test_acc[z]
        sub_best_acc = sub_basis_test_acc[z][0, 1]
        sub_All_writer.close()

        Sub_Result_FilePath = sub_log_dir + 'result_Summary.txt'
        with open(Sub_Result_FilePath, 'w') as f:
            f.write(str(subid) + '\n')
            f.write("***********- Best test accuracy -*************\n")
            f.write(str(sub_best_acc) + "\n")
            f.write("***********- All basisnums -*************\n")
            f.write(np.array2string(sub_basis_test_acc) + "\n")
            f.write("***********- All basisnums sorted -*************\n")
            f.write(np.array2string(sub_basis_test_acc_sorted) + "\n")

        All_summary.append(sub_basis_test_acc)
        All_summary_acc.append(sub_best_acc)
        All_ACC.update(sub_best_acc)
        writer.close()

        del trainloader, testloader
        gc.collect()

    ResultFilepath = data_config.Result_PATH + '/Result_summary_paper.txt'
    with open(ResultFilepath, 'w') as f:
        f.write("所有被试_测试集_最佳准确率平均值为:" + str(All_ACC.avg) + "\n")
        for i in range(len(subs_ran)):
            subid = subs_ran[i]
            f.write(f"subject" + str(subid).zfill(2) + "\n")
            f.write("最佳准确率：" + str(All_summary_acc[i]) + "\n")
            f.write("Summary:\n" + np.array2string(All_summary[i]) + "\n")

    print("所有被试_测试集_最佳准确率平均值为:" + str(All_ACC.avg))
