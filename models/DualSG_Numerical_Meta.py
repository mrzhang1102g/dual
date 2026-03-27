"""
DualSG_Numerical_Meta: 融合元数据的数值流模型

在 DualSG_Numerical 基础上，融入 KERN 的元数据嵌入思想:
- City Embedding (14 cities)
- Gender Embedding (2 genders)  
- Age Embedding (4 age groups)
- Element Embedding (173 elements)
- Time Embedding (48 weeks)

结构:
1. Patch Embedding (时序特征)
2. Metadata Embedding (元数据特征)
3. Feature Fusion (融合)
4. Transformer Encoder
5. Adaptive Importance Mask
6. Flatten Head 预测
"""

import torch
from torch import nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class AdaptiveImportanceMask(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.msa = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        self.linear_alpha = nn.Linear(d_model, 1)

    def forward(self, Ei):
        attended, _ = self.msa(Ei, Ei, Ei)
        alpha = torch.sigmoid(self.linear_alpha(attended))
        return alpha.squeeze(-1)


class MetadataEmbedding(nn.Module):
    """元数据嵌入模块 - 参考 KERN 的设计"""
    
    def __init__(self, d_model, num_cities=14, num_genders=2, num_ages=4, 
                 num_elements=173, num_times=48):
        super().__init__()
        self.d_model = d_model
        
        # 各类嵌入层
        self.city_embed = nn.Embedding(num_cities, d_model)
        self.gender_embed = nn.Embedding(num_genders, d_model)
        self.age_embed = nn.Embedding(num_ages, d_model)
        self.element_embed = nn.Embedding(num_elements, d_model)
        self.time_embed = nn.Embedding(num_times, d_model)
        
        # 融合层: 将多个嵌入融合为一个
        # city + gender + age -> group embedding
        self.group_fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model)
        )
        
        # 初始化
        nn.init.normal_(self.city_embed.weight, std=0.02)
        nn.init.normal_(self.gender_embed.weight, std=0.02)
        nn.init.normal_(self.age_embed.weight, std=0.02)
        nn.init.normal_(self.element_embed.weight, std=0.02)
        nn.init.normal_(self.time_embed.weight, std=0.02)
    
    def forward(self, city_ids, gender_ids, age_ids, element_ids, time_ids):
        """
        Args:
            city_ids: [B]
            gender_ids: [B]
            age_ids: [B]
            element_ids: [B]
            time_ids: [B, seq_len]
        Returns:
            group_emb: [B, d_model] - 用户群组嵌入
            element_emb: [B, d_model] - 元素嵌入
            time_emb: [B, seq_len, d_model] - 时间嵌入
        """
        # 获取各嵌入
        city_emb = self.city_embed(city_ids)      # [B, d_model]
        gender_emb = self.gender_embed(gender_ids)  # [B, d_model]
        age_emb = self.age_embed(age_ids)          # [B, d_model]
        element_emb = self.element_embed(element_ids)  # [B, d_model]
        time_emb = self.time_embed(time_ids)       # [B, seq_len, d_model]
        
        # 融合 city + gender + age -> group
        group_emb = self.group_fusion(
            torch.cat([city_emb, gender_emb, age_emb], dim=-1)
        )  # [B, d_model]
        
        return group_emb, element_emb, time_emb


class Model(nn.Module):
    """
    DualSG_Numerical_Meta: 融合元数据的数值流模型
    
    相比 DualSG_Numerical 增加:
    - 元数据嵌入 (城市、性别、年龄、元素、时间)
    - 时序特征与元数据特征的融合
    """
    
    def __init__(self, configs, patch_len=16, stride=8):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.args = configs
        
        padding = stride
        patch_len = configs.patch_len
        
        # ============ Patch Embedding ============
        if configs.patch_adaptive == 0:
            self.patch_embedding = PatchEmbedding(
                configs.d_model, patch_len, stride, padding, configs.dropout)
            self.num_patches = int((configs.seq_len - patch_len) / stride + 2)
        else:
            # 自适应多尺度 Patch Embedding
            self.num_patches1 = int((configs.seq_len - 8) / 4 + 2)
            self.num_patches2 = int((configs.seq_len - 16) / 8 + 2)
            self.num_patches3 = int((configs.seq_len - 32) / 16 + 2)
            
            total_patches = self.num_patches2
            
            if self.pred_len <= 24:
                ratios = [1.0, 0, 0]
            elif self.pred_len == 96:
                ratios = [0.75, 0.25, 0]
            elif self.pred_len == 192:
                ratios = [5/12, 7/12, 0]
            elif self.pred_len == 336:
                ratios = [1/6, 1/2, 1/3]
            else:
                ratios = [0, 7/12, 5/12]

            self.k1 = int(ratios[0] * total_patches)
            self.k2 = int(ratios[1] * total_patches)
            self.k3 = total_patches - self.k1 - self.k2

            self.k3 = min(self.k3, self.num_patches3)
            self.k2 = min(self.k2, self.num_patches2)
            self.k1 = min(self.k1, self.num_patches1)
            
            self.patch_embedding1 = PatchEmbedding(
                configs.d_model, patch_len=8, stride=4, padding=2, dropout=configs.dropout)
            self.patch_embedding2 = PatchEmbedding(
                configs.d_model, patch_len=16, stride=8, padding=4, dropout=configs.dropout)
            self.patch_embedding3 = PatchEmbedding(
                configs.d_model, patch_len=32, stride=16, padding=8, dropout=configs.dropout)

            remaining = total_patches - (self.k1 + self.k2 + self.k3)
            if remaining > 0:
                if ratios[2] >= max(ratios):
                    self.k3 += remaining
                elif ratios[0] >= max(ratios):
                    self.k1 += remaining
                else:
                    self.k2 += remaining
            
            self.num_patches = self.k1 + self.k2 + self.k3
        
        # ============ Metadata Embedding ============
        self.meta_embed = MetadataEmbedding(
            d_model=configs.d_model,
            num_cities=14,
            num_genders=2,
            num_ages=4,
            num_elements=173,
            num_times=48
        )
        
        # ============ Feature Fusion ============
        # 将 group + element 嵌入融合到每个 patch
        self.meta_fusion = nn.Sequential(
            nn.Linear(configs.d_model * 3, configs.d_model * 2),  # patch + group + element
            nn.ReLU(),
            nn.LayerNorm(configs.d_model * 2),
            nn.Linear(configs.d_model * 2, configs.d_model),
            nn.Dropout(configs.dropout)
        )
        
        self.num_channels = configs.enc_in
        
        # ============ Transformer Encoder ============
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2))
        )
        
        # ============ Adaptive Importance Mask ============
        self.aim = AdaptiveImportanceMask(d_model=configs.d_model, num_heads=configs.n_heads)
        
        # ============ Prediction Head ============
        if configs.patch_adaptive == 0:
            self.head_nf = configs.d_model * int((configs.seq_len - patch_len) / stride + 2)
        else:
            self.head_nf = configs.d_model * (self.k1 + self.k2 + self.k3)
            
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'long_term_forecast_meta']:
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                    head_dropout=configs.dropout)
    
    def apply_patch_embeddings(self, x_enc):
        """应用 Patch Embedding"""
        if self.args.patch_adaptive == 0:
            return self.patch_embedding(x_enc)
        else:
            enc1, n_vars1 = self.patch_embedding1(x_enc)
            enc2, n_vars2 = self.patch_embedding2(x_enc)
            enc3, n_vars3 = self.patch_embedding3(x_enc)
            
            enc3_part = enc3[:, :self.k3, :]
            start_idx = (self.num_patches2 - self.k2) // 2
            enc2_part = enc2[:, start_idx:start_idx+self.k2, :]
            enc1_part = enc1[:, -self.k1:, :]

            if self.k1 == 0:
                combined = torch.cat([enc3_part, enc2_part], dim=1)
            elif self.k3 == 0:
                combined = torch.cat([enc2_part, enc1_part], dim=1)
            else:
                combined = torch.cat([enc3_part, enc2_part, enc1_part], dim=1)
            
            return combined, n_vars1
    
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, 
                 city_ids=None, gender_ids=None, age_ids=None, element_ids=None):
        """
        数值流预测 (融合元数据)
        
        Args:
            x_enc: [B, seq_len, 1] 输入序列
            city_ids, gender_ids, age_ids, element_ids: [B] 元数据ID
        """
        B = x_enc.shape[0]
        
        # 1. Instance Normalization
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev
        
        # 2. Patch Embedding
        x_enc = x_enc.permute(0, 2, 1)  # [B, C, L]
        enc_out, n_vars = self.apply_patch_embeddings(x_enc)  # [B*C, num_patches, d_model]
        
        # 3. Metadata Embedding (如果提供了元数据)
        if city_ids is not None and gender_ids is not None:
            # 生成时间ID: 0, 1, 2, ..., seq_len-1
            time_ids = torch.arange(self.seq_len, device=x_enc.device).unsqueeze(0).expand(B, -1)
            
            # 获取元数据嵌入
            group_emb, element_emb, time_emb = self.meta_embed(
                city_ids, gender_ids, age_ids, element_ids, time_ids
            )
            # group_emb: [B, d_model]
            # element_emb: [B, d_model]
            
            # 将 group + element 扩展到每个 patch
            num_patches = enc_out.shape[1]
            group_expanded = group_emb.unsqueeze(1).expand(-1, num_patches, -1)  # [B, num_patches, d_model]
            element_expanded = element_emb.unsqueeze(1).expand(-1, num_patches, -1)  # [B, num_patches, d_model]
            
            # 融合: patch features + group + element
            fused = torch.cat([enc_out, group_expanded, element_expanded], dim=-1)  # [B, num_patches, d_model*3]
            enc_out = self.meta_fusion(fused)  # [B, num_patches, d_model]
        
        # 4. Adaptive Importance Mask
        alpha = self.aim(enc_out)
        enc_out = enc_out * alpha.unsqueeze(-1)
        
        # 5. Transformer Encoder
        enc_out, attns = self.encoder(enc_out)
        
        # 6. Reshape for prediction head
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)  # [B, C, d_model, patch_num]
        
        # 7. Prediction Head
        dec_out = self.head(enc_out)  # [B, C, pred_len]
        dec_out = dec_out.permute(0, 2, 1)  # [B, pred_len, C]
        
        # 8. De-Normalization
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        
        return dec_out
    
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                city_ids=None, gender_ids=None, age_ids=None, element_ids=None):
        """
        前向传播
        
        支持两种模式:
        1. 无元数据: 仅使用时序特征 (兼容原始调用方式)
        2. 有元数据: 融合时序特征和元数据嵌入
        """
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'long_term_forecast_meta']:
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec,
                                    city_ids, gender_ids, age_ids, element_ids)
            return dec_out[:, -self.pred_len:, :]
        return None
