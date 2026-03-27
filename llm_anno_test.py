import argparse
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from models.DualSG_Fit_Fusion import Model as FusionModel
from utils.metrics import metric


# 配置类：动态配置模型参数
class Configs:
    def __init__(self, args):
        # 基本配置
        self.task_name = 'fusion_forecast'
        self.is_training = 0
        self.model_id = 'FIT_Fusion_48_24_M0_residual_full'
        self.model = 'DualSG_Fit_Fusion'
        self.data = 'FIT_Fusion'
        self.inverse = True

        # 数据集配置
        self.root_path = './dataset/FIT_DualSG/'
        self.data_path = args.data_path
        self.features = 'S'

        # 时间序列长度配置
        self.seq_len = args.seq_len
        self.label_len = args.label_len
        self.pred_len = args.pred_len

        # 模型结构参数
        self.enc_in = args.enc_in
        self.dec_in = args.dec_in
        self.c_out = args.c_out
        self.e_layers = 2
        self.d_layers = 1
        self.n_heads = args.n_heads
        self.d_model = args.d_model
        self.d_ff = args.d_ff
        self.patch_adaptive = 1

        # 训练超参数
        self.batch_size = 32
        self.train_epochs = 100
        self.loss = 'MAE'
        self.learning_rate = 0.001
        self.lr_num = 0.001
        self.lr_text = 0.001
        self.patience = 20

        # 融合参数
        self.text_mode = 'residual'
        self.use_vol_prior = 1
        self.alpha = 1.0
        self.delta_scale = 1.0
        self.force_gain = -1
        self.caption_emb_path = args.caption_emb_path
        self.num_model_path = args.checkpoint_path

        # dropout
        self.dropout = 0.1

        # GPU 配置
        self.gpu = args.gpu
        self.device = torch.device(f'cuda:{self.gpu}' if torch.cuda.is_available() else 'cpu')


# 解析命令行参数
def parse_args():
    parser = argparse.ArgumentParser(description='DualSG_Fit_Fusion')

    # 数据路径
    parser.add_argument('--data_path', type=str, default="./dataset/FIT_DualSG/fit_dualsg_all_with_llm.json")
    parser.add_argument('--caption_emb_path', type=str, default="./dataset/FIT_DualSG/fit_caption_emb_all_with_llm.pt")
    parser.add_argument('--checkpoint_path', type=str, default="./checkpoints/FIT_Fusion_48_24_M0_residual_full_20260104_155547/checkpoint.pth")

    # 模型和训练参数
    parser.add_argument('--pred_len', type=int, default=24)
    parser.add_argument('--seq_len', type=int, default=48)
    parser.add_argument('--label_len', type=int, default=0)

    parser.add_argument('--enc_in', type=int, default=1)
    parser.add_argument('--dec_in', type=int, default=1)
    parser.add_argument('--c_out', type=int, default=1)

    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--d_ff', type=int, default=256)

    # GPU配置
    parser.add_argument('--gpu', type=int, default=0)

    # 使用parse_known_args()来避免解析Jupyter的额外参数
    args, unknown = parser.parse_known_args()
    return args


def main():
    args = parse_args()

    # 根据 args 初始化模型配置
    configs = Configs(args)

    # 加载tokenizer和模型
    text_encoder_name = "/root/zj/project/DualSG/weights/gpt2"
    tokenizer = AutoTokenizer.from_pretrained(text_encoder_name)
    model = FusionModel(configs, numerical_ckpt_path=args.checkpoint_path).cuda()

    # 读取数据
    with open(args.data_path, "r", encoding="utf-8") as f:
        data_llm = json.load(f)

    # 提取5000条数据
    data_llm_5000 = data_llm[:5000]
    texts_llm = []

    for item in data_llm_5000:
        llm_anno = item.get("llm_anno", {})
        caption = llm_anno.get("caption", "")
        texts_llm.append(caption if caption else "")

    # 加载caption embedding
    caption_emb_llm = torch.load(args.caption_emb_path)  # LLM生成的embedding

    # 自定义数据集
    class TestDataset(Dataset):
        def __init__(self, data, caption_emb, texts):
            self.data = data
            self.caption_emb = caption_emb
            self.texts = texts

        def __getitem__(self, index):
            item = self.data[index]
            series = item["series"]
            target = item["target"]
            caption_emb = self.caption_emb[index]
            return series, target, caption_emb, self.texts[index]

        def __len__(self):
            return len(self.data)

    # 创建DataLoader
    test_data_llm = TestDataset(data_llm_5000, caption_emb_llm, texts_llm)

    # 测试模型函数
    def test_model(model, test_loader, criterion):
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch_x, batch_y, caption_emb, text = batch
                batch_x, batch_y = batch_x.cuda(), batch_y.cuda()
                caption_emb = caption_emb.cuda()

                # 获取模型输出
                outputs = model(batch_x, caption_emb=caption_emb)
                preds.append(outputs.cpu().numpy())
                trues.append(batch_y.cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        # 计算评估指标
        mae, mse, rmse, mape, mspe, wape = metric(preds, trues)

        print(f'MAE: {mae:.6f}, MSE: {mse:.6f}, RMSE: {rmse:.6f}, MAPE: {mape * 100:.2f}%, MSPE: {mspe:.6f}, WAPE: {wape * 100:.2f}%')

        return mae, mse, rmse, mape, mspe, wape

    # 设置batch size
    batch_size = 32

    # 创建DataLoader
    test_loader_llm = DataLoader(test_data_llm, batch_size=batch_size, shuffle=False)

    # 使用MSE作为损失函数
    criterion = torch.nn.MSELoss()

    # 测试LLM生成的caption
    print("Testing with LLM-generated captions:")
    mae_llm, mse_llm, rmse_llm, mape_llm, mspe_llm, wape_llm = test_model(model, test_loader_llm, criterion)

    # 输出结果
    print("\nLLM-generated Test Results:")
    print(f"MAE: {mae_llm}, MSE: {mse_llm}, RMSE: {rmse_llm}, MAPE: {mape_llm * 100}%")


if __name__ == "__main__":
    main()
