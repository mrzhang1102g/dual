"""
DualSG Fusion Loader (FIT-only, with caption embedding)
=====================================================

仅支持 FIT 数据集，用于：
- 数值时间序列
- 元数据（city / gender / age / element）
- caption embedding（LLM 预处理，.pt）

特性：
- 支持 all 文件自动 70/10/20 切分
- 也支持直接传 train / val / test 切好的 json
- StandardScaler 仅对 FIT 使用（与 Meta Loader 对齐）
- caption embedding 与 split 严格对齐

返回：
  seq_x:[seq_len,1], seq_y:[pred_len,1],
  seq_x_mark:[seq_len,1], seq_y_mark:[pred_len,1],
  city_id, gender_id, age_id, element_id,
  caption_emb:[llm_dim]
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


# ======================================================
# FIT 元数据映射表
# ======================================================
CITY_MAP = {
    'Cape Town': 0, 'Hong Kong': 1, 'London': 2, 'Los Angeles': 3,
    'Milan': 4, 'Moscow': 5, 'New York': 6, 'Paris': 7,
    'Rio de Janeiro': 8, 'Seoul': 9, 'Shanghai': 10, 'Singapore': 11,
    'Sydney': 12, 'Tokyo': 13
}

GENDER_MAP = {'female': 0, 'male': 1}

AGE_MAP = {
    'age_lt_18': 0,
    'age_18_25': 1,
    'age_25_40': 2,
    'age_gt_40': 3
}


# ======================================================
# 工具函数
# ======================================================
def _is_all_mode(data_path: str) -> bool:
    """是否是全量文件（需要内部做70/10/20切分）"""
    base = os.path.basename(data_path)
    if "all" in base:
        return True
    if not any(k in base for k in ["train", "val", "test"]):
        return True
    return False


def _parse_fit_group(group: str):
    """
    解析 FIT group 字符串
    示例: "age:age_25_40__city:Hong Kong__gender:female"
    """
    city, gender, age = "London", "female", "age_25_40"  # 默认兜底
    for p in group.split("__"):
        if p.startswith("city:"):
            city = p.split(":", 1)[1]
        elif p.startswith("gender:"):
            gender = p.split(":", 1)[1]
        elif p.startswith("age:"):
            age = p.split(":", 1)[1]
    return city, gender, age


# ======================================================
# Dataset
# ======================================================
class Dataset_DualSG_Fit_Fusion(Dataset):
    """
    FIT Fusion Dataset
    """

    def __init__(
        self,
        root_path,
        flag="train",
        size=None,
        features="S",
        data_path="fit_dualsg_all.json",
        target="trend",
        scale=True,
        timeenc=0,
        freq="w",
        caption_emb_path=None,
        seasonal_patterns=None,
        split_ratio=(0.7, 0.1, 0.2),
    ):
        assert flag in ["train", "val", "test"]
        assert caption_emb_path is not None, "caption_emb_path must be provided!"

        self.flag = flag
        self.features = features
        self.target = target
        self.scale = scale

        self.root_path = root_path
        self.data_path = data_path
        self.caption_emb_path = caption_emb_path
        self.split_ratio = split_ratio

        # 序列长度
        if size is None:
            self.seq_len = 48
            self.label_len = 0
            self.pred_len = 24
        else:
            self.seq_len, self.label_len, self.pred_len = size

        # 固定 FIT meta size
        self.num_cities = len(CITY_MAP)
        self.num_genders = len(GENDER_MAP)
        self.num_ages = len(AGE_MAP)

        self.scaler = StandardScaler()
        self.element_map = {}

        # split 控制
        self.is_all_mode = _is_all_mode(self.data_path)
        self.total = None
        self.train_size = None
        self.val_size = None

        self.__read_data__()
        self.__load_caption_embedding__()

    # ==================================================
    # 读取并处理数据
    # ==================================================
    def __read_data__(self):
        # 1) 读取 JSON
        full_path = os.path.join(self.root_path, self.data_path)
        with open(full_path, "r") as f:
            full_data = json.load(f)

        # 2) split（仅对 all 模式）
        self.total = len(full_data)
        self.train_size = int(self.total * self.split_ratio[0])
        self.val_size = int(self.total * self.split_ratio[1])

        if self.is_all_mode:
            if self.flag == "train":
                data_list = full_data[:self.train_size]
            elif self.flag == "val":
                data_list = full_data[self.train_size:self.train_size + self.val_size]
            else:
                data_list = full_data[self.train_size + self.val_size:]
        else:
            data_list = full_data

        # 3) 构建 element_map（基于 full_data，保证一致）
        for item in full_data:
            element = item.get("metadata", {}).get("element", "unknown")
            if element not in self.element_map:
                self.element_map[element] = len(self.element_map)

        # 4) 提取数据
        self.series, self.targets = [], []
        self.city_ids, self.gender_ids, self.age_ids, self.element_ids = [], [], [], []

        for item in data_list:
            self.series.append(item["series"])
            self.targets.append(item["target"])

            meta = item.get("metadata", {})
            group = meta.get("group", "")
            element = meta.get("element", "unknown")

            city, gender, age = _parse_fit_group(group)

            self.city_ids.append(CITY_MAP.get(city, 0))
            self.gender_ids.append(GENDER_MAP.get(gender, 0))
            self.age_ids.append(AGE_MAP.get(age, 0))
            self.element_ids.append(self.element_map.get(element, 0))

        # 5) numpy
        self.series = np.array(self.series, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)
        self.city_ids = np.array(self.city_ids, dtype=np.int64)
        self.gender_ids = np.array(self.gender_ids, dtype=np.int64)
        self.age_ids = np.array(self.age_ids, dtype=np.int64)
        self.element_ids = np.array(self.element_ids, dtype=np.int64)

        # 6) 标准化（FIT 使用 StandardScaler）
        if self.scale:
            self.scaler.fit(self.series.reshape(-1, 1))
            self.series = self.scaler.transform(
                self.series.reshape(-1, 1)
            ).reshape(self.series.shape)
            self.targets = self.scaler.transform(
                self.targets.reshape(-1, 1)
            ).reshape(self.targets.shape)

        # 7) 时间特征（占位）
        self.data_stamp_x = np.arange(self.seq_len).reshape(-1, 1) / self.seq_len
        self.data_stamp_y = np.arange(self.pred_len).reshape(-1, 1) / self.pred_len

        print(f"[FIT-Fusion][{self.flag}] loaded {len(self.series)} samples")
        print(
            f"  Elements:{len(self.element_map)}, "
            f"Cities:{self.num_cities}, "
            f"Genders:{self.num_genders}, "
            f"Ages:{self.num_ages}"
        )

    # ==================================================
    # caption embedding 对齐
    # ==================================================
    def __load_caption_embedding__(self):
        print(f"[Fusion] Loading caption embedding from: {self.caption_emb_path}")
        full_emb = torch.load(self.caption_emb_path)

        if not isinstance(full_emb, torch.Tensor):
            full_emb = torch.tensor(full_emb)

        if self.is_all_mode:
            if full_emb.shape[0] != self.total:
                raise ValueError(
                    f"caption_emb count {full_emb.shape[0]} != json count {self.total}"
                )

            if self.flag == "train":
                emb = full_emb[:self.train_size]
            elif self.flag == "val":
                emb = full_emb[self.train_size:self.train_size + self.val_size]
            else:
                emb = full_emb[self.train_size + self.val_size:]
        else:
            if full_emb.shape[0] != len(self.series):
                raise ValueError(
                    f"caption_emb size {full_emb.shape[0]} != series size {len(self.series)}"
                )
            emb = full_emb

        self.caption_emb = emb.float()
        print(f"[Fusion] caption_emb aligned: {self.caption_emb.shape}")

    # ==================================================
    # Dataset API
    # ==================================================
    def __getitem__(self, index):
        return (
            self.series[index].reshape(-1, 1),
            self.targets[index].reshape(-1, 1),
            self.data_stamp_x,
            self.data_stamp_y,
            self.city_ids[index],
            self.gender_ids[index],
            self.age_ids[index],
            self.element_ids[index],
            self.caption_emb[index],
        )

    def __len__(self):
        return len(self.series)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(
            data.reshape(-1, 1)
        ).reshape(data.shape)
