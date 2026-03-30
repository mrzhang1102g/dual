import os
import torch

# ===== 基础数值流 =====
from models import DualSG_Numerical

# ===== FIT 系列 =====
from models import DualSG_Fit_Numerical_Meta
from models import DualSG_Fit_Fusion

# ===== Geo 系列 =====
from models import DualSG_Geo_Numerical_Meta
from models import DualSG_Geo_Fusion


class Exp_Basic(object):
    """
    实验基类
    负责：
    - 模型注册
    - 设备管理
    - 构建模型
    """

    def __init__(self, args):
        self.args = args

        # =====================================================
        # 模型注册表
        # =====================================================
        self.model_dict = {
            # ---------- baseline ----------
            'DualSG_Numerical': DualSG_Numerical,

            # ---------- FIT ----------
            'DualSG_Fit_Numerical_Meta': DualSG_Fit_Numerical_Meta,
            'DualSG_Fit_Fusion': DualSG_Fit_Fusion,

            # ---------- GeoStyle ----------
            'DualSG_Geo_Numerical_Meta': DualSG_Geo_Numerical_Meta,
            'DualSG_Geo_Fusion': DualSG_Geo_Fusion,
        }

        # =====================================================
        # 设备
        # =====================================================
        self.device = self._acquire_device()

        # =====================================================
        # 构建模型
        # =====================================================
        assert args.model in self.model_dict, \
            f"❌ Unknown model: {args.model}, available: {list(self.model_dict.keys())}"

        self.model = self._build_model(self.args).to(self.device)

    # =========================================================
    # 子类必须实现
    # =========================================================
    def _build_model(self, args):
        raise NotImplementedError

    # =========================================================
    # 设备管理
    # =========================================================
    def _acquire_device(self):
        if self.args.use_gpu and self.args.gpu_type == 'cuda':
            os.environ["CUDA_VISIBLE_DEVICES"] = (
                str(self.args.gpu)
                if not self.args.use_multi_gpu
                else self.args.devices
            )
            device = torch.device(f'cuda:{self.args.gpu}')
            print(f'Use GPU: cuda:{self.args.gpu}')

        elif self.args.use_gpu and self.args.gpu_type == 'mps':
            device = torch.device('mps')
            print('Use GPU: mps')

        else:
            device = torch.device('cpu')
            print('Use CPU')

        return device

    # =========================================================
    # 以下接口由具体 Exp 实现
    # =========================================================
    def _get_data(self, *args, **kwargs):
        raise NotImplementedError

    def vali(self, *args, **kwargs):
        raise NotImplementedError

    def train(self, *args, **kwargs):
        raise NotImplementedError

    def test(self, *args, **kwargs):
        raise NotImplementedError
