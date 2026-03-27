import os

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
import math

plt.switch_backend('agg')


def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == "cosine":
        lr_adjust = {epoch: args.learning_rate /2 * (1 + math.cos(epoch / args.train_epochs * math.pi))}
    elif args.lradj == 'type3':
        # KERN-style: 每20个epoch衰减为0.1倍
        lr_adjust = {epoch: args.learning_rate * (0.1 ** (epoch // 20))}
    else:
        return  # 不调整学习率
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss, model, path, task = 'None'):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path, task)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path, task)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path, task):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        if task == 'coarse':
            torch.save(model.state_dict(), path + '/' + 'checkpoint_coarse.pth')
        elif task == 'fine':
            torch.save(model.state_dict(), path + '/' + 'checkpoint_fine.pth')
        else:
            torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


# def visual(true, preds=None, name='./pic/test.pdf'):
#     """
#     Results visualization
#     """
#     plt.figure()
#     plt.plot(true, label='GroundTruth', linewidth=2)
#     if preds is not None:
#         plt.plot(preds, label='Prediction', linewidth=2)
#     plt.legend()
#     plt.savefig(name, bbox_inches='tight')
def visual(true, preds=None, name='./pic/test.pdf', history_len=None):
    """
    Results visualization (History + Forecast)
    true:  [history | future_gt]
    preds: [history | future_pred]
    history_len: length of history part
    """
    import matplotlib.pyplot as plt
    import numpy as np

    plt.figure(figsize=(10, 4))

    total_len = len(true)

    # 如果没给 history_len，就退化成原始行为（向后兼容）
    if history_len is None or preds is None:
        plt.plot(true, label='Ground Truth', linewidth=2)
        if preds is not None:
            plt.plot(preds, label='Prediction', linewidth=2)
        plt.legend()
        plt.savefig(name, bbox_inches='tight')
        plt.close()
        return

    T = history_len

    x_hist = np.arange(T)
    x_future = np.arange(T, total_len)

    # ===== 历史（只画一条真实线）=====
    plt.plot(
        x_hist,
        true[:T],
        color='gray',
        linestyle='--',
        linewidth=2,
        label='History (Observed)'
    )

    # 预测起点
    plt.axvline(
        x=T - 1,
        color='black',
        linestyle=':',
        linewidth=1,
        alpha=0.8
    )

    # ===== 未来：真实 vs 预测 =====
    plt.plot(
        x_future,
        true[T:],
        linewidth=2,
        label='Ground Truth (Future)'
    )

    plt.plot(
        x_future,
        preds[T:],
        linewidth=2,
        label='Prediction'
    )

    plt.xlabel('Time Step')
    plt.ylabel('Value')
    plt.legend()
    plt.tight_layout()
    plt.savefig(name, bbox_inches='tight')
    plt.close()



def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, 0, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred


def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)