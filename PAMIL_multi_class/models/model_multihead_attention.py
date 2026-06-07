import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.utils import initialize_weights
import numpy as np
import os
import math

class MultiHeadAttention(nn.Module):
    """Multi-Head Attention機構（Head毎の注意パターン制御機能付き）

    learnable_temperature: True の場合、head ごとの温度を nn.Parameter として学習させる。
    False の場合は従来どおり buffer として固定値扱いにする。
    """
    def __init__(self, d_model, n_heads, dropout=0.1, head_specialization=None,
                 temperature_per_head=None, learnable_temperature: bool = False):
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Query, Key, Value projection layers
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Output projection
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
        # Head毎の特殊化設定
        self.head_specialization = head_specialization  # 'global', 'local', 'mixed', 'custom'
        
        # Head毎の温度パラメータ (attention sharpnessを制御)
        # temperature_per_head が与えられた場合は「希望する初期温度」と解釈し、
        # learnable_temperature=True のときは [t_min, t_max] 内に収まるようロジットへ写像する。
        if temperature_per_head is not None:
            base_t = torch.tensor(temperature_per_head, dtype=torch.float32)
        else:
            # デフォルト: 全ヘッド一様に 1.0 から開始
            base_t = torch.ones(n_heads, dtype=torch.float32)

        self.learnable_temperature = learnable_temperature

        if learnable_temperature:
            # 学習可能な温度パラメータとして扱う（内部的にはロジットを保持し、
            # 実際の温度は [t_min, t_max] = [0.1, 1.0] に制約する）
            t_min, t_max = 0.1, 1.0
            eps = 1e-3
            # 希望初期温度を安全な範囲にクランプしてからロジットへ変換
            base_clamped = torch.clamp(base_t, t_min + eps, t_max - eps)
            logits = torch.log((base_clamped - t_min) / (t_max - base_clamped))

            self.register_buffer('temperature_min', torch.tensor(t_min, dtype=torch.float32))
            self.register_buffer('temperature_max', torch.tensor(t_max, dtype=torch.float32))
            self.temperature_per_head = nn.Parameter(logits)
        else:
            # 固定温度としてそのまま利用
            self.register_buffer('temperature_per_head', base_t)
        
        # Head毎の位置バイアス (spatial attention bias)
        if head_specialization in ['local', 'mixed', 'custom']:
            self.position_bias = nn.Parameter(torch.randn(n_heads, 1, 1))
            self.head_masks = self._create_head_masks()
        else:
            self.position_bias = None
            self.head_masks = None
    
    def _create_head_masks(self):
        """Head毎の注意領域マスクを作成"""
        masks = []
        for head_idx in range(self.n_heads):
            if self.head_specialization == 'local':
                # 各headが異なる局所領域に注目
                mask_type = head_idx % 4  # 4種類の局所パターン
                masks.append(mask_type)
            elif self.head_specialization == 'mixed':
                # グローバル + ローカル の混合
                is_global = head_idx % 2 == 0
                masks.append('global' if is_global else 'local')
            elif self.head_specialization == 'pathology':
                # 病理学的特徴別 (医療画像特化)
                pathology_types = ['nuclear', 'cytoplasm', 'boundary', 'tissue']
                masks.append(pathology_types[head_idx % 4])
            elif self.head_specialization == 'spatial':
                # 空間スケール別
                spatial_types = ['fine', 'neighbor', 'medium', 'global']
                masks.append(spatial_types[head_idx % 4])
            elif self.head_specialization == 'diagnostic':
                # 診断段階別
                diagnostic_types = ['abnormal', 'chromatin', 'density', 'background']
                masks.append(diagnostic_types[head_idx % 4])
            else:  # custom
                masks.append(f'custom_{head_idx}')
        return masks
        
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear projections and reshape for multi-head attention
        Q = self.W_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)  # (batch, n_heads, seq_len, d_k)
        K = self.W_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)    # (batch, n_heads, seq_len, d_k)
        V = self.W_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)  # (batch, n_heads, seq_len, d_k)
        
        # Scaled dot-product attention
        attention, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # Concatenate heads and put through final linear layer
        attention = attention.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(attention)
        
        return output, attention_weights
    
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # Head毎の温度スケーリング
        if hasattr(self, 'temperature_per_head'):
            # scores: (batch, n_heads, seq_len, seq_len)
            # learnable_temperature=True の場合はロジットを [t_min, t_max] に写像してから使用する。
            if isinstance(self.temperature_per_head, nn.Parameter) and \
               hasattr(self, 'temperature_min') and hasattr(self, 'temperature_max'):
                t_min = self.temperature_min
                t_max = self.temperature_max
                # 有効温度: t = t_min + (t_max - t_min) * sigmoid(logits)
                eff_t = t_min + (t_max - t_min) * torch.sigmoid(self.temperature_per_head)
                t = eff_t.view(1, self.n_heads, 1, 1)
            else:
                # 従来どおりの固定温度
                t = self.temperature_per_head.view(1, self.n_heads, 1, 1)
            scores = scores / t
        
        # Head毎の位置バイアス適用
        if self.position_bias is not None:
            scores = scores + self.position_bias.unsqueeze(-1)
        
        # Head毎の特殊化マスク適用
        if self.head_specialization and self.head_masks:
            scores = self._apply_head_specialization_masks(scores)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attention = torch.matmul(attention_weights, V)
        
        return attention, attention_weights
    
    def _apply_head_specialization_masks(self, scores):
        """Head毎の特殊化マスクを適用
        クロスアテンションにも対応するため、マスクサイズは (q_len, k_len) に合わせて生成する。
        これにより、query長とkey長が異なる場合でも安全に動作する。
        """
        batch_size, n_heads, q_len, k_len = scores.shape

        for head_idx in range(n_heads):
            mask_type = self.head_masks[head_idx]

            if mask_type == 'global':
                # グローバル注意: マスクなし
                continue
            elif mask_type == 'local' or isinstance(mask_type, int):
                # ローカル注意: query位置 i に対し、key の近傍のみ許可
                local_range = 3  # 近隣3ステップ
                mask = torch.zeros(q_len, k_len, device=scores.device)
                # queryとkeyで長さが異なる場合、線形対応づけで近傍を定義
                for i in range(q_len):
                    center = int(round(i * (k_len - 1) / max(q_len - 1, 1)))
                    start = max(0, center - local_range)
                    end = min(k_len, center + local_range + 1)
                    mask[i, start:end] = 1
                scores[:, head_idx, :, :] = scores[:, head_idx, :, :] * mask - 1e9 * (1 - mask)
            elif mask_type in ['nuclear', 'cytoplasm', 'boundary', 'tissue', 'fine', 'neighbor', 'medium',
                               'abnormal', 'chromatin', 'density', 'background']:
                # 医療画像特化パターンは本来 self-attention（正方マスク）設計。
                # クロスアテンション時は query/key 長が異なるため、
                # key側にのみパターンを生成し、各query行へ複製して適用する。
                base = self._create_medical_mask(mask_type, head_idx, k_len, scores.device)  # (k_len, k_len)
                # key次元に対する選択マスク（列方向に集約）
                key_mask = (base.max(dim=0).values > 0).float()  # (k_len,)
                mask = key_mask.unsqueeze(0).expand(q_len, k_len)  # (q_len, k_len)
                scores[:, head_idx, :, :] = scores[:, head_idx, :, :] * mask - 1e9 * (1 - mask)
            elif 'custom' in str(mask_type):
                # カスタムパターン: k_lenに基づいて列方向マスクを作成し、query行へ複製
                custom_square = self._create_custom_mask(head_idx, k_len, scores.device)  # (k_len, k_len)
                key_mask = (custom_square.max(dim=0).values > 0).float()  # (k_len,)
                mask = key_mask.unsqueeze(0).expand(q_len, k_len)
                scores[:, head_idx, :, :] = scores[:, head_idx, :, :] * mask - 1e9 * (1 - mask)

        return scores
    
    def _create_custom_mask(self, head_idx, seq_len, device):
        """Head毎のカスタムマスクを作成"""
        mask = torch.ones(seq_len, seq_len, device=device)
        
        if head_idx == 0:
            # Head 0: 対角線周辺に注目
            mask = torch.eye(seq_len, device=device)
            for i in range(1, min(3, seq_len)):
                mask += torch.eye(seq_len, k=i, device=device)
                mask += torch.eye(seq_len, k=-i, device=device)
        elif head_idx == 1:
            # Head 1: 長距離依存に注目
            step = max(1, seq_len // 4)
            for i in range(0, seq_len, step):
                for j in range(0, seq_len, step):
                    mask[i, j] = 1
        elif head_idx == 2:
            # Head 2: 特定の範囲に集中
            mid = seq_len // 2
            range_size = seq_len // 4
            start = max(0, mid - range_size)
            end = min(seq_len, mid + range_size)
            mask = torch.zeros(seq_len, seq_len, device=device)
            mask[start:end, start:end] = 1
        # 他のheadはデフォルト（全領域）
        
        return mask
    
    def _create_medical_mask(self, mask_type, head_idx, seq_len, device):
        """医療画像特化のマスクパターンを作成"""
        mask = torch.ones(seq_len, seq_len, device=device)
        
        if mask_type == 'nuclear':
            # 核特徴に特化: 中心集約型パターン
            center_ratio = 0.3  # 中心30%の領域に集中
            center_size = int(seq_len * center_ratio)
            start = (seq_len - center_size) // 2
            end = start + center_size
            mask = torch.zeros(seq_len, seq_len, device=device)
            mask[start:end, start:end] = 1
            # 対角線要素を強化（自己注意）
            mask += 0.5 * torch.eye(seq_len, device=device)
            
        elif mask_type == 'cytoplasm':
            # 細胞質特徴: 中範囲の関係性
            ring_inner = int(seq_len * 0.2)
            ring_outer = int(seq_len * 0.6)
            mask = torch.zeros(seq_len, seq_len, device=device)
            center = seq_len // 2
            for i in range(seq_len):
                for j in range(seq_len):
                    dist = abs(i - center) + abs(j - center)  # マンハッタン距離
                    if ring_inner <= dist <= ring_outer:
                        mask[i, j] = 1
                        
        elif mask_type == 'boundary':
            # 境界特徴: エッジ検出パターン
            mask = torch.zeros(seq_len, seq_len, device=device)
            # ラプラシアン風のパターン
            for i in range(seq_len):
                if i > 0: mask[i, i-1] = 1      # 上
                if i < seq_len-1: mask[i, i+1] = 1  # 下
                mask[i, i] = -2  # 中心（負の重み）
            mask = torch.clamp(mask, 0, 1)  # 0-1に正規化
            
        elif mask_type == 'tissue':
            # 組織構造: 広域パターン
            step = max(1, seq_len // 8)
            mask = torch.zeros(seq_len, seq_len, device=device)
            for i in range(0, seq_len, step):
                for j in range(0, seq_len, step):
                    # 周辺も含めた領域
                    for di in range(-step//2, step//2 + 1):
                        for dj in range(-step//2, step//2 + 1):
                            ni, nj = i + di, j + dj
                            if 0 <= ni < seq_len and 0 <= nj < seq_len:
                                mask[ni, nj] = 1
                                
        elif mask_type == 'fine':
            # 微細構造: 最近隣のみ
            mask = torch.eye(seq_len, device=device)
            for i in range(seq_len-1):
                mask[i, i+1] = mask[i+1, i] = 1
                
        elif mask_type == 'neighbor':
            # 近隣関係: 3x3近傍
            mask = torch.zeros(seq_len, seq_len, device=device)
            for i in range(seq_len):
                for offset in [-1, 0, 1]:
                    j = i + offset
                    if 0 <= j < seq_len:
                        mask[i, j] = 1
                        
        elif mask_type == 'abnormal':
            # 異常検出: 高コントラストパターン
            mask = torch.zeros(seq_len, seq_len, device=device)
            # チェッカーボードパターン
            for i in range(seq_len):
                for j in range(seq_len):
                    if (i + j) % 4 == 0:  # 4x4ブロックパターン
                        mask[i, j] = 1
                        
        elif mask_type == 'chromatin':
            # クロマチンパターン: 規則的な点在パターン
            mask = torch.zeros(seq_len, seq_len, device=device)
            spacing = max(2, seq_len // 10)
            for i in range(0, seq_len, spacing):
                for j in range(0, seq_len, spacing):
                    # 小さなクラスター
                    for di in range(-1, 2):
                        for dj in range(-1, 2):
                            ni, nj = i + di, j + dj
                            if 0 <= ni < seq_len and 0 <= nj < seq_len:
                                mask[ni, nj] = 1
                                
        elif mask_type == 'density':
            # 密度パターン: グラデーション
            mask = torch.zeros(seq_len, seq_len, device=device)
            center = seq_len // 2
            for i in range(seq_len):
                for j in range(seq_len):
                    dist = ((i - center) ** 2 + (j - center) ** 2) ** 0.5
                    # ガウシアン風の重み
                    weight = torch.exp(torch.tensor(-dist / (seq_len / 4)))
                    mask[i, j] = weight
                    
        elif mask_type == 'background':
            # 背景組織: 疎なサンプリング
            mask = torch.zeros(seq_len, seq_len, device=device)
            sample_rate = max(1, seq_len // 6)
            for i in range(0, seq_len, sample_rate):
                for j in range(0, seq_len, sample_rate):
                    mask[i, j] = 1
        
        # マスクを0-1範囲に正規化
        if mask.max() > 1:
            mask = mask / mask.max()
        
        return mask

class MultiHeadAttn_Net_Gated(nn.Module):
    """Multi-Head Attentionを使用したGated Attention Network"""
    def __init__(self, L=1024, D=256, dropout=False, dropout_rate=0.25, n_proto=10, n_classes=1, n_heads=4,
                 head_specialization=None, temperature_per_head=None,
                 cross_bidirectional: bool = False, cross_merge: str = 'avg',
                 learnable_temperature: bool = False):
        super(MultiHeadAttn_Net_Gated, self).__init__()
        self.n_heads = n_heads
        self.n_classes = n_classes
        self.n_proto = n_proto
        
        # Feature projection layers
        self.attention_a = nn.Sequential(
            nn.Linear(L, D),
            nn.Tanh()
        )
        
        self.attention_b = nn.Sequential(
            nn.Linear(L, D),
            nn.Sigmoid()
        )
        
        if dropout:
            self.attention_a.append(nn.Dropout(dropout_rate))
            self.attention_b.append(nn.Dropout(dropout_rate))
        
        # Multi-head attention for prototype-patch interaction
        self.multihead_attention = MultiHeadAttention(
            D, n_heads, dropout_rate if dropout else 0.0,
            head_specialization=head_specialization,
            temperature_per_head=temperature_per_head,
            learnable_temperature=learnable_temperature
        )

        # Optional: reverse-direction attention (prototypes attend to patches)
        self.cross_bidirectional = cross_bidirectional
        assert cross_merge in ['avg', 'sum', 'concat'], "cross_merge must be one of ['avg','sum','concat']"
        self.cross_merge = cross_merge
        if self.cross_bidirectional:
            self.multihead_attention_rev = MultiHeadAttention(
                D, n_heads, dropout_rate if dropout else 0.0,
                head_specialization=head_specialization,
                temperature_per_head=temperature_per_head,
                learnable_temperature=learnable_temperature
            )
            if self.cross_merge == 'concat':
                # concat 後に元次元へ戻す投影
                self.fuse_proj = nn.Linear(D * 2, D)
        
        # Final attention score computation
        self.attention_c = nn.Linear(n_proto, n_classes)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(D)
        
    def forward(self, proto, x):
        """
        Args:
            proto: [n_proto, feature_dim] - prototype features
            x: [n_patches, feature_dim] - patch features
        Returns:
            proto_A: [n_patches, n_proto] - prototype-patch similarity
            A: [n_patches, n_classes] - attention scores for classification
            attention_weights: Multi-head attention weights
        """
        # Feature transformation
        proto_transformed = self.attention_a(proto)  # [n_proto, D]
        x_transformed = self.attention_b(x)          # [n_patches, D]
        
        # Add batch dimension for multi-head attention
        proto_batch = proto_transformed.unsqueeze(0)  # [1, n_proto, D]
        x_batch = x_transformed.unsqueeze(0)          # [1, n_patches, D]
        
        # Multi-head cross-attention: patches attend to prototypes
        # Query: patches, Key/Value: prototypes
        attended_patches, attention_weights = self.multihead_attention(
            query=x_batch,      # [1, n_patches, D]
            key=proto_batch,    # [1, n_proto, D]
            value=proto_batch   # [1, n_proto, D]
        )
        
        # Remove batch dimension
        attended_patches = attended_patches.squeeze(0)  # [n_patches, D]
        
        # Optional: reverse-direction cross-attention (prototypes attend to patches)
        if self.cross_bidirectional:
            attended_protos, attention_weights_rev = self.multihead_attention_rev(
                query=proto_batch,   # [1, n_proto, D]
                key=x_batch,         # [1, n_patches, D]
                value=x_batch        # [1, n_patches, D]
            )
            attended_protos = attended_protos.squeeze(0)  # [n_proto, D]

            # Fuse attended features
            if self.cross_merge == 'avg':
                proto_side = attended_protos
                patch_side = attended_patches
                # Compute similarity both ways then平均
                proto_A1 = torch.mm(patch_side, proto_transformed.T)    # [N, P]
                proto_A2 = torch.mm(x_transformed, attended_protos.T)   # [N, P]
                proto_A = 0.5 * (proto_A1 + proto_A2)
            elif self.cross_merge == 'sum':
                proto_side = attended_protos
                patch_side = attended_patches
                proto_A = torch.mm(patch_side, proto_transformed.T) + torch.mm(x_transformed, proto_side.T)
            else:  # 'concat'
                # Concatenate features before similarity
                fused_patches = torch.cat([attended_patches, x_transformed], dim=-1)  # [N, 2D]
                fused_protos  = torch.cat([proto_transformed, attended_protos], dim=-1)  # [P, 2D]
                fused_patches = self.fuse_proj(fused_patches)  # [N, D]
                fused_protos  = self.fuse_proj(fused_protos)   # [P, D]
                proto_A = torch.mm(fused_patches, fused_protos.T)
            # For consistency, use forward attention weights (predominant direction)
            attention_weights_out = attention_weights
        else:
            # Residual connection and layer normalization（片方向）
            attended_patches = self.layer_norm(attended_patches + x_transformed)
            # Compute prototype-patch similarity using attended features
            proto_A = torch.mm(attended_patches, proto_transformed.T)  # [n_patches, n_proto]
            attention_weights_out = attention_weights
        
        # Final attention scores for classification
        A = self.attention_c(proto_A)  # [n_patches, n_classes]
        
        return proto_A, A, attention_weights_out

class PAMIL_MultiHead(nn.Module):
    """Multi-Head Attentionを使用したPAMIL"""
    def __init__(self, L=None, gate=True, size_arg='small', dropout=False, dropout_rate=0.25,
                 n_protos=10, n_classes=3, proto_path=None, proto_pred=False,
                 proto_weight=0.5, inst_pred=False, k_sample=8, n_heads=4,
                 head_specialization=None, temperature_per_head=None,
                 cross_bidirectional: bool = False, cross_merge: str = 'avg',
                 learnable_temperature: bool = False,
                 topk: int = None):
        super(PAMIL_MultiHead, self).__init__()
        
        self.size_dict = {"small": [1024, 512, 256], "big": [768, 512, 384]}
        size = self.size_dict[size_arg]
        # override input feature dim if provided
        if L is not None:
            try:
                size[0] = int(L)
            except Exception:
                pass
        
        self.n_protos = n_protos
        self.n_classes = n_classes
        self.proto_pred = proto_pred
        self.dropout_rate = dropout_rate
        self.n_heads = n_heads
        self.topk = topk  # Top-k pooling (None = disabled, use standard softmax)
        
        # Initialize prototypes
        if proto_path:
            proto_init = torch.from_numpy(np.load(proto_path))
            # If loaded prototype dim differs from expected input dim, adapt size[0]
            try:
                proto_dim = int(proto_init.shape[1])
                if proto_dim != size[0]:
                    print(f"[INFO] prototype file {proto_path} has dim={proto_dim}; overriding model input dim {size[0]} -> {proto_dim}")
                    size[0] = proto_dim
            except Exception:
                pass
            self.proto = nn.Parameter(proto_init, requires_grad=True)
        else:
            print(f"Initializing prototype vectors for Multi-Head Attention (n_heads={n_heads})")
            proto_init = torch.randn(n_protos, size[0])
            self.proto = nn.Parameter(proto_init, requires_grad=True)
        
        # Feature projection
        fc = [nn.Linear(size[0], size[1]), nn.ReLU()]
        if dropout:
            fc.append(nn.Dropout(dropout_rate))
        self.fc = nn.Sequential(*fc)
        
        # Multi-Head Attention Network
        self.attention_net = MultiHeadAttn_Net_Gated(
            L=size[1], D=size[2], dropout=dropout, dropout_rate=dropout_rate,
            n_proto=n_protos, n_classes=n_classes, n_heads=n_heads,
            head_specialization=head_specialization, temperature_per_head=temperature_per_head,
            cross_bidirectional=cross_bidirectional, cross_merge=cross_merge,
            learnable_temperature=learnable_temperature
        )
        
        # Bag-level classifiers
        bag_classifiers = [nn.Linear(size[1], 1) for i in range(n_classes)]
        self.classifiers = nn.ModuleList(bag_classifiers)
        
        # Prototype prediction classifier
        proto_pred_classifier = [nn.Linear(size[1], n_classes)]
        self.proto_pred_classifier = nn.Sequential(*proto_pred_classifier)
        
        if proto_pred:
            self.proto_weight = proto_weight
            from models.model_protoattention import KL_Divergence_Loss
            self.ERloss_function = KL_Divergence_Loss()
        
        # Instance prediction (CLAM-style)
        self.inst_pred = inst_pred
        self.k_sample = k_sample
        if inst_pred:
            instance_classifiers = [nn.Linear(size[1], 2) for i in range(n_classes)]
            self.instance_classifiers = nn.ModuleList(instance_classifiers)
            self.instance_loss_fn = nn.CrossEntropyLoss()
    
    def inst_eval(self, A, h, classifier):
        """Instance evaluation for CLAM-style instance loss"""
        device = h.device
        if len(A.shape) == 1:
            A = A.view(1, -1)
        
        k = min(self.k_sample, A.shape[-1])
        
        top_p_ids = torch.topk(A, k)[1][-1]
        top_p = torch.index_select(h, dim=0, index=top_p_ids)
        top_n_ids = torch.topk(-A, k, dim=1)[1][-1]
        top_n = torch.index_select(h, dim=0, index=top_n_ids)
        
        p_targets = self.create_positive_targets(k, device)
        n_targets = self.create_negative_targets(k, device)
        
        all_targets = torch.cat([p_targets, n_targets], dim=0)
        all_instances = torch.cat([top_p, top_n], dim=0)
        logits = classifier(all_instances)
        all_preds = torch.topk(logits, 1, dim=1)[1].squeeze(1)
        instance_loss = self.instance_loss_fn(logits, all_targets)
        
        return instance_loss, all_preds, all_targets
    
    def inst_eval_out(self, A, h, classifier):
        """Instance evaluation for negative class"""
        device = h.device
        if len(A.shape) == 1:
            A = A.view(1, -1)
        
        k = min(self.k_sample, A.shape[-1])
        top_p_ids = torch.topk(A, k)[1][-1]
        top_p = torch.index_select(h, dim=0, index=top_p_ids)
        p_targets = self.create_negative_targets(k, device)
        logits = classifier(top_p)
        p_preds = torch.topk(logits, 1, dim=1)[1].squeeze(1)
        instance_loss = self.instance_loss_fn(logits, p_targets)
        
        return instance_loss, p_preds, p_targets
    
    @staticmethod
    def create_positive_targets(length, device):
        return torch.full((length,), 1, device=device).long()
    
    @staticmethod
    def create_negative_targets(length, device):
        return torch.full((length,), 0, device=device).long()
    
    def forward(self, h, inst_pred=False, label=None):
        result_dict = {}
        device = h.device
        
        # Feature projection
        proto = self.fc(self.proto)  # [n_proto, D]
        h = self.fc(h)               # [n_patches, D]
        
        # Multi-head attention
        proto_A, A_raw, attention_weights = self.attention_net(proto, h)
        
        # Store attention weights for analysis
        result_dict['attention_weights'] = attention_weights
        result_dict['n_heads'] = self.n_heads
        
        # Transpose for consistency with original PAMIL
        A_raw = torch.transpose(A_raw, 1, 0)  # [n_classes, n_patches]
        if self.topk is not None:
            k = min(self.topk, A_raw.shape[1])
            topk_vals, topk_idx = torch.topk(A_raw, k, dim=1)
            A = torch.zeros_like(A_raw)
            A.scatter_(1, topk_idx, F.softmax(topk_vals, dim=1))
        else:
            A = F.softmax(A_raw, dim=1)       # softmax over patches
        
        # Aggregate features
        M = torch.mm(A, h)  # [n_classes, feature_dim]
        
        # Classification
        logits = torch.empty(1, self.n_classes).float().to(device)
        for c in range(self.n_classes):
            logits[0, c] = self.classifiers[c](M[c])
        
        # Prototype prediction branch
        if self.proto_pred:
            proto_score, _ = torch.max(proto_A, dim=0)  # [n_proto]
            proto_score = proto_score / torch.max(proto_score)
            proto_score = F.softmax(proto_score.unsqueeze(0), dim=1)  # [1, n_proto]
            proto_M = torch.mm(proto_score, proto)  # [1, feature_dim]
            proto_logits = self.proto_pred_classifier(proto_M)
            
            loss_er = self.ERloss_function(logits, proto_logits)
            logits = logits * (1 - self.proto_weight) + proto_logits * self.proto_weight
            result_dict['loss_er'] = loss_er
        
        # Instance prediction
        if inst_pred:
            loss_inst = torch.tensor(0., device=h.device)
            
            if label.dim() == 1:
                label_bn = torch.zeros(self.n_classes, device=label.device)
                label_bn[label.long()] = 1
                label_binary = label_bn
            else:
                label_binary = label
            
            for c in range(self.n_classes):
                inst_label = label_binary[c] if label_binary.dim() == 1 else label_binary[0, c]
                instance_classifier = self.instance_classifiers[c]
                
                if inst_label == 1:
                    instance_loss, preds, targets = self.inst_eval(A, h, instance_classifier)
                else:
                    instance_loss, preds, targets = self.inst_eval_out(A, h, instance_classifier)
                
                loss_inst += instance_loss
            
            loss_inst /= self.n_classes
            result_dict['loss_inst'] = loss_inst
        
        # Clustering losses
        loss_clst = torch.sum(torch.max(F.softmax(proto_A, dim=1), dim=1)[0]) / proto_A.shape[0]
        loss_proto_clst = torch.sum(torch.max(F.softmax(proto_A, dim=1), dim=0)[0]) / proto_A.shape[1]
        
        # Final predictions
        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.argmax(logits)
        
        # Store results
        result_dict['A_raw'] = A_raw
        result_dict['proto_A'] = proto_A
        result_dict['features'] = M
        result_dict['loss_clst'] = loss_clst
        result_dict['loss_proto_clst'] = loss_proto_clst
        
        return logits, Y_prob, Y_hat, result_dict

# Alias for backward compatibility
PAMIL = PAMIL_MultiHead

def create_multihead_pamil(n_heads=4, **kwargs):
    """Multi-Head PAMIL作成のヘルパー関数"""
    return PAMIL_MultiHead(n_heads=n_heads, **kwargs)

# Push function (同じロジックを使用)
def push(loader, model, epoch, save_proto=False, result_dir=None, cur=None):
    """Prototype push operation for Multi-Head PAMIL"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Get prototype-class matrix
    proto_class_matrix = model.attention_net.attention_c.weight.data
    proto_class_matrix = proto_class_matrix.detach().cpu()
    _, proto_class = torch.max(proto_class_matrix, axis=0)
    
    with torch.no_grad():
        max_similarity = [-1e5 for _ in range(model.n_protos)]
        mid_proto = torch.zeros((model.proto.shape))
        best_patients = ['' for _ in range(model.n_protos)]
        best_cors = ['' for _ in range(model.n_protos)]
        
        for batch_idx, (data, label, cors, inst_label, slide_id) in enumerate(loader):
            data, label = data.to(device), label.to(device)
            cors = cors[0]
            slide_id = slide_id[0]
            label = label[0]
            
            _, _, _, instance_dict = model(data)
            proto_A = instance_dict['proto_A']
            
            indexs = [-1 for _ in range(model.n_protos)]
            for i in range(model.n_protos):
                if label == proto_class[i]:
                    p_index = np.where(inst_label == proto_class[i])[0]
                    if len(p_index) == 0:
                        continue
                    
                    row = proto_A[:, i]
                    max_index = p_index[torch.argmax(row[p_index])]
                    
                    while max_index in indexs:
                        row[max_index] = -1e5
                        max_index = p_index[torch.argmax(row[p_index])]
                    indexs[i] = max_index
                    
                    if proto_A[indexs[i], i] > max_similarity[i]:
                        max_similarity[i] = proto_A[indexs[i], i]
                        mid_proto[i, :] = data[indexs[i], :]
                        best_patients[i] = slide_id
                        best_cors[i] = cors[indexs[i]]
        
        # Update prototypes
        model.proto = torch.nn.Parameter(mid_proto.to(device), requires_grad=True)
        
        if save_proto:
            save_push_result(epoch=epoch, patients=best_patients, coords=best_cors, 
                           save_path=result_dir, cur=cur)
    
    print('Multi-Head PAMIL Push Done!')

def save_push_result(epoch, patients, coords, save_path='result_folder/pmil_result/', cur=None):
    """Save push results"""
    gpf_dict = {'patients_id': patients, 'coords': coords}
    torch.save(gpf_dict, os.path.join(save_path, f"multihead_proto_{epoch}_s_{cur}.ckpt"))