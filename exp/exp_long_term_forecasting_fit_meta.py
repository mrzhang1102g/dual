"""
长期预测实验 (FIT-only，带元数据)

支持 DualSG_Numerical_Meta 模型，在训练和测试时传递元数据。
- 仅支持 FIT
- 完整保留结果保存 / 指标输出 / PDF 可视化
"""

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric

import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast_Fit_Meta(Exp_Basic):
    """长期预测实验（FIT-only，带元数据）"""

    def __init__(self, args):
        super().__init__(args)

    # ============================================================
    # Model
    # ============================================================
    def _build_model(self, args):
        model = self.model_dict[args.model].Model(args).float()
        if args.use_multi_gpu and args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    # ============================================================
    # Data
    # ============================================================
    def _get_data(self, flag):
        return data_provider(self.args, flag)

    # ============================================================
    # Optimizer / Loss
    # ============================================================
    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        if self.args.loss == 'MAE':
            return nn.L1Loss()
        return nn.MSELoss()

    # ============================================================
    # Validation
    # ============================================================
    def vali(self, vali_data, vali_loader, criterion):
        self.model.eval()
        losses = []

        with torch.no_grad():
            for batch in vali_loader:
                (
                    batch_x, batch_y,
                    batch_x_mark, batch_y_mark,
                    city_ids, gender_ids, age_ids, element_ids
                ) = batch

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                city_ids = city_ids.long().to(self.device)
                gender_ids = gender_ids.long().to(self.device)
                age_ids = age_ids.long().to(self.device)
                element_ids = element_ids.long().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :])
                dec_inp = torch.cat(
                    [batch_y[:, :self.args.label_len, :], dec_inp],
                    dim=1
                ).to(self.device)

                outputs = self.model(
                    batch_x, batch_x_mark, dec_inp, batch_y_mark,
                    city_ids, gender_ids, age_ids, element_ids
                )

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                loss = criterion(outputs, batch_y)
                losses.append(loss.item())

        self.model.train()
        return np.mean(losses)

    # ============================================================
    # Train
    # ============================================================
    def train(self, setting):
        train_data, train_loader = self._get_data('train')
        vali_data, vali_loader = self._get_data('val')
        test_data, test_loader = self._get_data('test')

        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)

        early_stopping = EarlyStopping(
            patience=self.args.patience,
            verbose=True
        )

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            self.model.train()
            train_loss = []
            epoch_time = time.time()

            for batch in train_loader:
                model_optim.zero_grad()

                (
                    batch_x, batch_y,
                    batch_x_mark, batch_y_mark,
                    city_ids, gender_ids, age_ids, element_ids
                ) = batch

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                city_ids = city_ids.long().to(self.device)
                gender_ids = gender_ids.long().to(self.device)
                age_ids = age_ids.long().to(self.device)
                element_ids = element_ids.long().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :])
                dec_inp = torch.cat(
                    [batch_y[:, :self.args.label_len, :], dec_inp],
                    dim=1
                ).to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(
                            batch_x, batch_x_mark, dec_inp, batch_y_mark,
                            city_ids, gender_ids, age_ids, element_ids
                        )
                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                        loss = criterion(outputs, batch_y)

                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    outputs = self.model(
                        batch_x, batch_x_mark, dec_inp, batch_y_mark,
                        city_ids, gender_ids, age_ids, element_ids
                    )
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    model_optim.step()

                train_loss.append(loss.item())

            train_loss = np.mean(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print(
                f"Epoch {epoch + 1} | "
                f"Train {train_loss:.6f} | "
                f"Val {vali_loss:.6f} | "
                f"Test {test_loss:.6f} | "
                f"Time {time.time() - epoch_time:.2f}s"
            )

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.adjust:
                adjust_learning_rate(model_optim, epoch + 1, self.args)

        self.model.load_state_dict(
            torch.load(os.path.join(path, 'checkpoint.pth'), map_location='cpu')
        )
        return self.model

    # ============================================================
    # Test（完整保留结果保存 + 可视化）
    # ============================================================
    def test(self, setting, test=0):
        test_data, test_loader = self._get_data('test')

        if test:
            self.model.load_state_dict(
                torch.load(
                    os.path.join('./checkpoints/' + setting, 'checkpoint.pth'),
                    map_location='cpu'
                )
            )

        preds, trues = [], []

        folder_path = './results/' + setting + '/'
        os.makedirs(folder_path, exist_ok=True)

        self.model.eval()
        start_time = time.time()

        with torch.no_grad():
            for batch in test_loader:
                (
                    batch_x, batch_y,
                    batch_x_mark, batch_y_mark,
                    city_ids, gender_ids, age_ids, element_ids
                ) = batch

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                city_ids = city_ids.long().to(self.device)
                gender_ids = gender_ids.long().to(self.device)
                age_ids = age_ids.long().to(self.device)
                element_ids = element_ids.long().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :])
                dec_inp = torch.cat(
                    [batch_y[:, :self.args.label_len, :], dec_inp],
                    dim=1
                ).to(self.device)

                outputs = self.model(
                    batch_x, batch_x_mark, dec_inp, batch_y_mark,
                    city_ids, gender_ids, age_ids, element_ids
                )

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                preds.append(outputs.cpu().numpy())
                trues.append(batch_y.cpu().numpy())

        print(f"Inference time: {time.time() - start_time:.2f}s")

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        if self.args.inverse:
            preds = test_data.inverse_transform(preds)
            trues = test_data.inverse_transform(trues)

        mae, mse, rmse, mape, mspe, wape = metric(preds, trues)

        print('\n' + '=' * 50)
        print('Test Results (FIT)')
        print('=' * 50)
        print(f'MAE:  {mae:.6f}')
        print(f'MSE:  {mse:.6f}')
        print(f'RMSE: {rmse:.6f}')
        print(f'MAPE: {mape * 100:.2f}%')
        print(f'WAPE: {wape * 100:.2f}%')
        print('=' * 50 + '\n')

        # ===== 原有保存逻辑（完整保留）=====
        with open("result_long_term_forecast_meta.txt", 'a') as f:
            f.write(setting + "  \n")
            f.write(
                f'MAE: {mae:.6f}, MSE: {mse:.6f}, RMSE: {rmse:.6f}, '
                f'MAPE: {mape * 100:.2f}%, WAPE: {wape * 100:.2f}%'
            )
            f.write('\n\n')

        np.save(folder_path + 'metrics.npy',
                np.array([mae, mse, rmse, mape, mspe, wape]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        self._plot_predictions(preds, trues, folder_path, setting)

        return mae, mse, rmse, mape, mspe, wape

    # ============================================================
    # Visualization（完整保留）
    # ============================================================
    def _plot_predictions(self, preds, trues, folder_path, setting, num_samples=10):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages

        test_results_path = './test_results/' + setting + '/'
        os.makedirs(test_results_path, exist_ok=True)

        pdf_path = test_results_path + 'predictions.pdf'

        np.random.seed(42)
        total_samples = preds.shape[0]
        sample_indices = np.random.choice(
            total_samples,
            min(num_samples, total_samples),
            replace=False
        )

        with PdfPages(pdf_path) as pdf:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(
                f'DualSG_Fit_Numerical_Meta Prediction Results\n{setting}',
                fontsize=14
            )

            ax = axes[0, 0]
            ax.scatter(trues.flatten()[::100],
                       preds.flatten()[::100],
                       alpha=0.3, s=1)
            ax.plot(
                [trues.min(), trues.max()],
                [trues.min(), trues.max()],
                'r--', lw=2
            )
            ax.set_title('Prediction vs Ground Truth')

            ax = axes[0, 1]
            errors = preds.flatten() - trues.flatten()
            ax.hist(errors, bins=50, edgecolor='black', alpha=0.7)
            ax.axvline(x=0, color='r', linestyle='--')
            ax.set_title(f'Error Distribution (Mean: {errors.mean():.4f})')

            ax = axes[1, 0]
            mae_per_step = np.mean(np.abs(preds - trues), axis=0).squeeze()
            ax.bar(range(len(mae_per_step)), mae_per_step)
            ax.set_title('MAE per Prediction Step')

            ax = axes[1, 1]
            ax.axis('off')
            table = ax.table(
                cellText=[
                    ['MAE', f'{metric(preds, trues)[0]:.6f}'],
                    ['MSE', f'{metric(preds, trues)[1]:.6f}'],
                    ['RMSE', f'{metric(preds, trues)[2]:.6f}'],
                    ['MAPE', f'{metric(preds, trues)[3]*100:.2f}%'],
                    ['WAPE', f'{metric(preds, trues)[5]*100:.2f}%'],
                ],
                colLabels=['Metric', 'Value'],
                loc='center',
                cellLoc='center'
            )
            table.scale(1.2, 1.5)

            plt.tight_layout()
            pdf.savefig(fig)
            plt.close()

            for idx in sample_indices:
                fig, ax = plt.subplots(figsize=(12, 4))
                ax.plot(trues[idx].squeeze(), label='GT')
                ax.plot(preds[idx].squeeze(), label='Pred')
                ax.legend()
                ax.set_title(f'Sample {idx}')
                pdf.savefig(fig)
                plt.close()

        print(f'✅ Predictions PDF saved to: {pdf_path}')
