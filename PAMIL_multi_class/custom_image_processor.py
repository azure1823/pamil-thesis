#!/usr/bin/env python3
"""
独自の画像データでPAMILを使用するための前処理スクリプト
1. 画像からパッチ特徴量を抽出
2. データセット用のCSVファイルを作成
"""

import os
import re
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from pathlib import Path
import argparse
import gc

# PIL の画像サイズ制限を解除（WSI画像処理のため）
Image.MAX_IMAGE_PIXELS = None

# WSI画像処理の警告を抑制
import warnings
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

class MemoryManager:
    """
    メモリ管理ユーティリティクラス
    大きなWSI画像処理時のメモリリークを防ぐ
    """
    
    @staticmethod
    def cleanup_variables(*variables):
        """
        指定された変数を明示的に削除
        
        Args:
            *variables: 削除する変数のリスト
        """
        for var in variables:
            if var is not None:
                del var
    
    @staticmethod
    def force_garbage_collection():
        """
        強制的なガベージコレクション実行
        
        なぜ必要か:
        1. Pythonの参照カウント方式では循環参照があると自動回収されない
        2. 大きなオブジェクト（WSI画像、numpy配列）は即座に解放されない場合がある
        3. GPU/CPUメモリを効率的に使うため定期的な強制回収が必要
        """
        # Python標準のガベージコレクション実行
        collected = gc.collect()
        return collected
    
    @staticmethod
    def clear_gpu_cache():
        """
        GPUメモリキャッシュのクリア
        
        なぜ必要か:
        1. PyTorchはGPUメモリを積極的にキャッシュする
        2. 大きな画像を連続処理するとGPUメモリ不足になる
        3. 明示的なクリアで次の画像処理のためのメモリを確保
        """
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            # GPU同期も実行（処理完了を保証）
            torch.cuda.synchronize()
    
    @staticmethod
    def comprehensive_cleanup(*variables):
        """
        包括的なメモリクリーンアップ
        
        Args:
            *variables: 削除する変数のリスト
        """
        # 1. 変数の明示的削除
        MemoryManager.cleanup_variables(*variables)
        
        # 2. ガベージコレクション実行
        collected = MemoryManager.force_garbage_collection()
        
        # 3. GPUメモリキャッシュクリア
        MemoryManager.clear_gpu_cache()
        
        return collected
    
    @staticmethod
    def get_memory_info():
        """
        現在のメモリ使用量情報を取得（可能な場合）
        """
        info = {}
        
        # GPU メモリ情報
        if torch.cuda.is_available():
            info['gpu_allocated'] = torch.cuda.memory_allocated() / 1024**3  # GB
            info['gpu_cached'] = torch.cuda.memory_reserved() / 1024**3  # GB
        
        return info

class CustomImageProcessor:
    def __init__(self, 
                 input_dirs, 
                 output_dir, 
                 patch_size=512, 
                 feature_dim=1024,
                 device=None,
                 backbone: str = 'resnet50',
                 use_deform_aspp: bool = False,
                 aspp_out_channels: int = 256,
                 aspp_steps: int = 3,
                 min_tissue_ratio: float = 0.0,
                 min_luma_std: float = 0.0):
        """
        Args:
            input_dirs: 入力画像ディレクトリ（単一のパスまたはパスのリスト）
            output_dir: 出力特徴量ディレクトリ
            patch_size: パッチサイズ (default: 512)
            feature_dim: 特徴量次元数 (default: 1024)
            device: 使用デバイス
        """
        # 単一ディレクトリの場合はリストに変換
        if isinstance(input_dirs, (str, Path)):
            self.input_dirs = [Path(input_dirs)]
        else:
            self.input_dirs = [Path(d) for d in input_dirs]
        
        self.output_dir = Path(output_dir)
        self.patch_size = patch_size
        self.feature_dim = feature_dim
        self.use_deform_aspp = use_deform_aspp
        self.aspp_out_channels = aspp_out_channels
        self.aspp_steps = aspp_steps
        # backbone choice (resnet50, resnet101, efficientnet_b0)
        self.backbone = str(backbone).lower()
        self.min_tissue_ratio = float(min_tissue_ratio)
        self.min_luma_std = float(min_luma_std)
        
        # 入力ディレクトリの存在確認
        for input_dir in self.input_dirs:
            if not input_dir.exists():
                print(f"[WARNING] Input directory does not exist: {input_dir}")
        
        # デバイス設定
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        print(f"Using device: {self.device}")
        print(f"Input directories: {[str(d) for d in self.input_dirs]}")
        
        # 出力ディレクトリ作成
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 特徴抽出モデルの準備
        self.model = self._prepare_model()
        
        # --- 自動検出: モデルの出力次元を確認して self.feature_dim を更新 ---
        try:
            # ダミー入力を用いて出力次元を検出（フォワードで得られる最後の次元を使用）
            dummy = torch.zeros(1, 3, 224, 224).to(self.device)
            with torch.no_grad():
                out = self.model(dummy)
            if isinstance(out, torch.Tensor):
                if out.ndim == 1:
                    detected = int(out.shape[0])
                else:
                    detected = int(out.shape[1])
                if detected != int(self.feature_dim):
                    print(f"[INFO] Detected model feature_dim={detected} (requested {self.feature_dim}). Updating to detected value.")
                    self.feature_dim = detected
        except Exception as e:
            print(f"[WARN] Feature-dim auto-detection failed: {e}")
        # 前処理の準備
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def _estimate_tissue_ratio(self, pil_patch) -> float:
        """HSVベースの簡易組織率推定（白背景を除外するためのスクリーニング）"""
        hsv = np.array(pil_patch.convert("HSV"), dtype=np.uint8)
        S = hsv[..., 1]
        V = hsv[..., 2]
        tissue = (S >= 20) & (V <= 240)
        return float(tissue.mean())

    def _luma_std(self, pil_patch) -> float:
        """輝度の標準偏差で低コントラスト領域を検出"""
        g = np.array(pil_patch.convert("L"), dtype=np.float32)
        return float(g.std())
    
    def _prepare_model(self):
        """特徴抽出モデルの準備
        - デフォルト: ResNet50(+FC)でベクトルを直接出力
        - --use_deform_aspp 指定時: ResNetのバックボーン + DeformASPP + GAP + FC
        """
        import torch.nn as nn
        from torchvision import models as _models

        backbone_choice = getattr(self, 'backbone', 'resnet50').lower()

        # --- DINOv2 / Virchow2 support ---
        # Try to load pathology-pretrained DINOv2/Virchow2-style model via timm if requested.
        if backbone_choice in ['virchow2', 'dino_vitbase16', 'dino_vitl16', 'dino_vitb16']:
            try:
                import timm
                import torch.nn as nn
                # prefer explicit dino model names if available in timm
                preferred_names = []
                if backbone_choice == 'virchow2':
                    # user may have a local virchow2 alias; prefer common DINO names
                    preferred_names = ['dino_vitbase16', 'dino_vitl16', 'vit_base_patch16_224']
                else:
                    preferred_names = [backbone_choice, 'dino_vitbase16', 'dino_vitl16', 'vit_base_patch16_224']

                model = None
                for name in preferred_names:
                    try:
                        model = timm.create_model(name, pretrained=True, num_classes=0)
                        model_name_used = name
                        break
                    except Exception:
                        model = None

                if model is None:
                    raise RuntimeError("timm: no suitable DINO/ViT model found for requested backbone")

                # Build a wrapper that returns a pooled feature vector
                class DinoWrapper(nn.Module):
                    def __init__(self, base_model):
                        super().__init__()
                        self.base = base_model
                        self.pool = nn.AdaptiveAvgPool2d(1)

                    def forward(self, x):
                        # many timm ViT implementations expose forward_features
                        if hasattr(self.base, 'forward_features'):
                            feat = self.base.forward_features(x)
                        else:
                            feat = self.base(x)
                        # feat may be (B, C) or (B, C, H, W)
                        if feat.ndim == 4:
                            feat = self.pool(feat).flatten(1)
                        elif feat.ndim == 3:
                            # (B, N, C) -> pool over tokens
                            feat = feat.mean(dim=1)
                        return feat

                wrapped = DinoWrapper(model)
                wrapped.eval().to(self.device)
                return wrapped
            except Exception as e:
                print(f"[WARN] Failed to load DINOv2/Virchow2 via timm: {e}. Falling back to standard backbones.")

        # --- UNI2 support (pathology-specialized ViT) ---
        if backbone_choice in ['uni2', 'uni']:
            try:
                from transformers import AutoModel, AutoImageProcessor
                
                # Load UNI2 model and preprocessor from HuggingFace
                model_id = "MahmoodLab/UNI"
                try:
                    processor = AutoImageProcessor.from_pretrained(model_id)
                except Exception:
                    print(f"[WARN] Could not load UNI2 preprocessor; using default ImageNet normalization")
                    processor = None
                
                base_model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
                base_model.eval().to(self.device)
                
                # Build wrapper for feature extraction
                class UNI2Wrapper(nn.Module):
                    def __init__(self, model, preprocessor, feat_dim, device):
                        super().__init__()
                        self.model = model
                        self.processor = preprocessor
                        self.feat_dim = feat_dim
                        self.device = device
                        # UNI2 output is typically 1024d; project if needed
                        self.fc = nn.Linear(1024, feat_dim) if feat_dim != 1024 else None
                    
                    def forward(self, x):
                        # x: input tensor [B, 3, H, W] (already normalized by external pipeline)
                        with torch.no_grad():
                            # Apply UNI2 preprocessing if available
                            if self.processor is not None:
                                processed = self.processor(x, return_tensors="pt")
                                processed = {k: v.to(self.device) for k, v in processed.items()}
                                outputs = self.model(**processed)
                            else:
                                # Use model directly (expects normalized input)
                                outputs = self.model(x)
                            
                            # Extract pooled output [B, 1024]
                            if hasattr(outputs, 'pooler_output'):
                                feat = outputs.pooler_output
                            else:
                                # Fallback: use last hidden state mean pooling
                                feat = outputs.last_hidden_state.mean(dim=1)
                        
                        # Project to desired feature_dim if needed
                        if self.fc is not None:
                            feat = self.fc(feat)
                        return feat
                
                wrapped = UNI2Wrapper(base_model, processor, self.feature_dim, self.device)
                wrapped.eval().to(self.device)
                return wrapped
            except Exception as e:
                print(f"[WARN] Failed to load UNI2 via transformers: {e}. Falling back to standard backbones.")

        # --- DINOv2 (HuggingFace transformers) ---
        if backbone_choice in ['dinov2', 'dinov2-base', 'dinov2_base']:
            from transformers import AutoModel

            base_model = AutoModel.from_pretrained("facebook/dinov2-base")
            base_model.eval().to(self.device)

            class DINOv2Wrapper(nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model
                def forward(self, x):
                    return self.model(x).last_hidden_state[:, 0, :]  # CLS token (B, 768)

            wrapped = DINOv2Wrapper(base_model)
            wrapped.eval().to(self.device)
            return wrapped

        # Helper to safe-get weights enum for newer torchvision
        def _get_weights_enum(model_name):
            try:
                return getattr(_models, model_name)
            except Exception:
                return None

        # --- ResNet50 / ResNet101 path (no DeformASPP) ---
        if backbone_choice in ['resnet50', 'resnet101'] and not getattr(self, 'use_deform_aspp', False):
            try:
                if backbone_choice == 'resnet50':
                    weights = getattr(_models, 'ResNet50_Weights')
                    res = _models.resnet50(weights=weights.DEFAULT)
                else:
                    weights = getattr(_models, 'ResNet101_Weights')
                    res = _models.resnet101(weights=weights.DEFAULT)
            except Exception:
                # fallback older torchvision
                res = getattr(_models, backbone_choice)(pretrained=True)

            in_features = res.fc.in_features if hasattr(res.fc, 'in_features') else 2048
            res.fc = nn.Linear(in_features, self.feature_dim)
            res.eval().to(self.device)
            return res

        # --- EfficientNet B0 path ---
        if backbone_choice.startswith('efficientnet') and not getattr(self, 'use_deform_aspp', False):
            try:
                weights = getattr(_models, 'EfficientNet_B0_Weights')
                ef = _models.efficientnet_b0(weights=weights.DEFAULT)
            except Exception:
                ef = _models.efficientnet_b0(pretrained=True)

            # Replace classifier's final linear with desired feature dim
            try:
                if isinstance(ef.classifier, nn.Sequential):
                    last = ef.classifier[-1]
                    in_f = last.in_features
                    ef.classifier[-1] = nn.Linear(in_f, self.feature_dim)
                else:
                    in_f = ef.classifier.in_features
                    ef.classifier = nn.Linear(in_f, self.feature_dim)
                ef.eval().to(self.device)
                return ef
            except Exception:
                # wrapper fallback
                class EfWrapper(nn.Module):
                    def __init__(self, model, feat_dim):
                        super().__init__()
                        self.backbone = model
                        self.pool = nn.AdaptiveAvgPool2d(1)
                        # efficientnet_b0 feature channels typical: 1280
                        self.fc = nn.Linear(1280, feat_dim)
                    def forward(self, x):
                        x = self.backbone.features(x)
                        x = self.pool(x).flatten(1)
                        return self.fc(x)
                wrapped = EfWrapper(ef, self.feature_dim)
                wrapped.eval().to(self.device)
                return wrapped

        # --- ConvNeXt (tiny / base) ---
        if backbone_choice.startswith('convnext') and not getattr(self, 'use_deform_aspp', False):
            try:
                if backbone_choice == 'convnext_tiny':
                    weights = getattr(_models, 'ConvNeXt_Tiny_Weights')
                    m = _models.convnext_tiny(weights=weights.DEFAULT)
                else:
                    weights = getattr(_models, 'ConvNeXt_Base_Weights')
                    m = _models.convnext_base(weights=weights.DEFAULT)
            except Exception:
                # fallback older torchvision
                m = getattr(_models, backbone_choice)(pretrained=True)

            try:
                if isinstance(m.classifier, nn.Sequential):
                    last = m.classifier[-1]
                    in_f = last.in_features
                    m.classifier[-1] = nn.Linear(in_f, self.feature_dim)
                else:
                    in_f = m.classifier.in_features
                    m.classifier = nn.Linear(in_f, self.feature_dim)
                m.eval().to(self.device)
                return m
            except Exception:
                # safe wrapper: global pool + fc
                class CNWrapper(nn.Module):
                    def __init__(self, model, feat_dim):
                        super().__init__()
                        self.backbone = model
                        self.pool = nn.AdaptiveAvgPool2d(1)
                        # typical convnext_tiny channels: 768
                        self.fc = nn.Linear(768, feat_dim)
                    def forward(self, x):
                        x = self.backbone.features(x)
                        x = self.pool(x).flatten(1)
                        return self.fc(x)
                wrapped = CNWrapper(m, self.feature_dim)
                wrapped.eval().to(self.device)
                return wrapped

        # --- DeformASPP path (uses ResNet backbone regardless of choice) ---
        # if getattr(self, 'use_deform_aspp', False):
        #     try:
        #         import sys
        #         from pathlib import Path as _Path
        #         root_dir = str(_Path(__file__).resolve().parents[1])  # /PAMIL-main
        #         if root_dir not in sys.path:
        #             sys.path.append(root_dir)
        #         from Image.tardmodel import DeformASPP  # type: ignore
        #     except Exception as e:
        #         print(f"[WARN] DeformASPP import failed ({e}); falling back to plain ResNet50")
        #         try:
        #             weights = getattr(_models, 'ResNet50_Weights')
        #             resnet = _models.resnet50(weights=weights.DEFAULT)
        #         except Exception:
        #             resnet = _models.resnet50(pretrained=True)
        #         resnet.fc = nn.Linear(2048, self.feature_dim)
        #         resnet.eval().to(self.device)
        #         return resnet
        #
        #     # Build ResNet backbone and DeformASPP head
        #     try:
        #         weights = getattr(_models, 'ResNet50_Weights')
        #         base_res = _models.resnet50(weights=weights.DEFAULT)
        #     except Exception:
        #         base_res = _models.resnet50(pretrained=True)
        #
        #     class ResNetBackbone(nn.Module):
        #         def __init__(self, base: nn.Module):
        #             super().__init__()
        #             self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        #             self.layer1 = base.layer1
        #             self.layer2 = base.layer2
        #             self.layer3 = base.layer3
        #             self.layer4 = base.layer4
        #         def forward(self, x):
        #             x = self.stem(x)
        #             x = self.layer1(x)
        #             x = self.layer2(x)
        #             x = self.layer3(x)
        #             x = self.layer4(x)
        #             return x
        #
        #     class DeformASPPHead(nn.Module):
        #         def __init__(self, backbone: nn.Module, in_ch: int, out_ch: int, steps: int, feat_dim: int):
        #             super().__init__()
        #             self.backbone = backbone
        #             self.aspp = DeformASPP(in_ch, out_ch, steps=steps)
        #             self.pool = nn.AdaptiveAvgPool2d(1)
        #             self.fc = nn.Linear(out_ch, feat_dim)
        #         def forward(self, x):
        #             fmap = self.backbone(x)
        #             feat_map, *_ = self.aspp(fmap)
        #             vec = self.pool(feat_map).flatten(1)
        #             return self.fc(vec)
        #
        #     backbone = ResNetBackbone(base_res)
        #     model = DeformASPPHead(
        #         backbone=backbone,
        #         in_ch=2048,
        #         out_ch=int(getattr(self, 'aspp_out_channels', 256)),
        #         steps=int(getattr(self, 'aspp_steps', 3)),
        #         feat_dim=self.feature_dim,
        #     )
        #     model.eval().to(self.device)
        #     return model

        # 最終フォールバック: plain ResNet50
        try:
            weights = getattr(_models, 'ResNet50_Weights')
            resnet = _models.resnet50(weights=weights.DEFAULT)
        except Exception:
            resnet = _models.resnet50(pretrained=True)
        resnet.fc = nn.Linear(2048, self.feature_dim)
        resnet.eval().to(self.device)
        return resnet
    
    def extract_patches_and_features(self, image_path):
        """画像からパッチを抽出し、特徴量を計算（WSI対応版）"""
        try:
            # 処理開始前のメモリ状態を記録
            memory_info_before = MemoryManager.get_memory_info()
            if memory_info_before:
                print(f"  Memory before: GPU {memory_info_before.get('gpu_allocated', 0):.2f}GB allocated, {memory_info_before.get('gpu_cached', 0):.2f}GB cached")
            
            # 画像読み込み
            print(f"  Opening image: {image_path}")
            img = Image.open(image_path).convert("RGB")
            W, H = img.size
            
            # 画像サイズ情報を表示
            total_pixels = W * H
            estimated_patches = ((W // self.patch_size) * (H // self.patch_size))
            print(f"  Image size: {W} x {H} pixels ({total_pixels:,} total pixels)")
            print(f"  Estimated patches: {estimated_patches:,}")
            
            # メモリ使用量の概算を表示
            estimated_memory_mb = (estimated_patches * self.feature_dim * 4) / (1024 * 1024)  # 4 bytes per float32
            print(f"  Estimated memory usage: {estimated_memory_mb:.1f} MB")
            
            if estimated_patches > 10000:
                print(f"  [WARNING] Large number of patches ({estimated_patches:,}). This may take a while...")
                
            # 非常に大きな画像の場合は事前にガベージコレクション
            if estimated_patches > 50000:
                print(f"  [INFO] Pre-processing cleanup for very large image...")
                MemoryManager.comprehensive_cleanup()
            
            features = []
            coords = []
            patch_count = 0
            
            # パッチ抽出と特徴量計算（patch_features.pyと同じロジック）
            for y in range(0, H - self.patch_size + 1, self.patch_size):
                for x in range(0, W - self.patch_size + 1, self.patch_size):
                    # パッチ切り出し
                    patch = img.crop((x, y, x + self.patch_size, y + self.patch_size))
                    
                    # 背景・低コントラストスクリーニング
                    if self.min_tissue_ratio > 0.0:
                        tr = self._estimate_tissue_ratio(patch)
                        if tr < self.min_tissue_ratio:
                            del patch
                            continue
                    if self.min_luma_std > 0.0:
                        ls = self._luma_std(patch)
                        if ls < self.min_luma_std:
                            del patch
                            continue

                    # 前処理とGPUに転送
                    tensor = self.transform(patch).unsqueeze(0).to(self.device)
                    
                    # 特徴量抽出
                    with torch.no_grad():
                        feat = self.model(tensor).cpu().numpy().squeeze()
                    
                    features.append(feat)
                    coords.append((x, y))
                    patch_count += 1
                    
                    # 進捗表示（大きな画像の場合）
                    if patch_count % 1000 == 0 and estimated_patches > 5000:
                        progress = (patch_count / estimated_patches) * 100
                        print(f"    Progress: {patch_count:,}/{estimated_patches:,} patches ({progress:.1f}%)")
                        
                        # 大量パッチ処理時の中間メモリクリーンアップ
                        if patch_count % 5000 == 0:
                            MemoryManager.clear_gpu_cache()
                    
                    # パッチオブジェクトとテンソルの明示的削除
                    # 理由: 小さなオブジェクトでも大量に蓄積するとメモリリークの原因になる
                    del patch, tensor, feat
            
            # === 重要なメモリクリーンアップセクション ===
            
            # 1. 画像オブジェクトを明示的に削除してメモリを解放
            # 理由: 大きなWSI画像はRAMを大量消費するため、処理後すぐに解放が必要
            print(f"  [MEMORY] Cleaning up image object ({total_pixels:,} pixels)")
            del img
            
            # 2. ガベージコレクション実行
            # 理由: Pythonの参照カウントだけでは回収されないオブジェクトを強制的に削除
            collected_objects = MemoryManager.force_garbage_collection()
            if collected_objects > 0:
                print(f"  [MEMORY] Garbage collected {collected_objects} objects")
            
            # 3. GPU メモリキャッシュクリア
            # 理由: 次の画像処理のためのGPUメモリを確保
            MemoryManager.clear_gpu_cache()
            
            features = np.array(features)
            coords = np.array(coords)
            
            # パッチが抽出されなかった場合の処理
            if features.shape[0] == 0:
                print(f"  [SKIP] {image_path} has no patches")
                return None, None
            
            # 処理後のメモリ状態を記録
            memory_info_after = MemoryManager.get_memory_info()
            if memory_info_after:
                print(f"  Memory after: GPU {memory_info_after.get('gpu_allocated', 0):.2f}GB allocated, {memory_info_after.get('gpu_cached', 0):.2f}GB cached")
            
            print(f"  Successfully extracted {features.shape[0]:,} patches")
            return features, coords
            
        except Exception as e:
            print(f"  Error processing {image_path}: {e}")
            # エラー時もメモリクリーンアップを実行
            MemoryManager.comprehensive_cleanup()
            return None, None
    
    def process_single_image(self, image_path, label=0):
        """単一画像の処理（patch_features.pyベース）"""
        print(f"Processing: {image_path}")
        
        features, coords = self.extract_patches_and_features(image_path)
        
        if features is None or len(features) == 0:
            print(f"[SKIP] {image_path} - no patches extracted")
            return None
        
        # ファイル名からスライドIDを生成
        slide_id = Path(image_path).stem
        
        # インスタンスラベル（各パッチに同じラベルを割り当て）
        inst_label = np.full(features.shape[0], label, dtype=np.int32)
        
        # 保存（patch_features.pyと同じ形式）
        output_path = self.output_dir / f"{slide_id}_20x.npy"
        np.save(output_path, {
            "feature": features,
            "index": coords,
            "inst_label": inst_label,
            "meta": {"backbone": self.backbone, "feature_dim": int(self.feature_dim)}
        })
        
        print(f"[SAVED] {output_path.name} → {features.shape}, inst_label.shape={inst_label.shape}")
        return slide_id, label
    
    def process_directory(self, label_mapping=None):
        """複数ディレクトリ内の全画像を処理（patch_features.pyベース）
        
        Args:
            label_mapping: ファイル名パターンとラベルのマッピング辞書
                          例: {'class_A_*.jpg': 0, 'class_B_*.png': 1}
                          または {'subdir_name': label} の形式
                          または {'/path/to/dir1': 0, '/path/to/dir2': 1} の形式
        """
        # サポートする画像拡張子
        image_extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
        
        processed_data = []
        
        # 複数ディレクトリを順番に処理
        for dir_idx, input_dir in enumerate(self.input_dirs):
            if not input_dir.exists():
                print(f"[WARNING] Directory does not exist: {input_dir}")
                continue
                
            print(f"\nProcessing directory {dir_idx + 1}/{len(self.input_dirs)}: {input_dir}")
            
            # ディレクトリパスベースのラベリング
            dir_label = None
            if label_mapping:
                # 絶対パスでマッチング
                if str(input_dir) in label_mapping:
                    dir_label = label_mapping[str(input_dir)]
                # ディレクトリ名でマッチング
                elif input_dir.name in label_mapping:
                    dir_label = label_mapping[input_dir.name]
            
            # サブディレクトリベースのラベリング
            if label_mapping and all(isinstance(k, str) and '.' not in k for k in label_mapping.keys()) and dir_label is None:
                for subdir, label in label_mapping.items():
                    subdir_path = input_dir / subdir
                    if subdir_path.exists():
                        print(f"  Processing subdirectory: {subdir_path}")
                        for img_file in sorted(subdir_path.iterdir(), key=lambda p: p.name.lower()):
                            if img_file.suffix.lower() in image_extensions:
                                try:
                                    # ファイル名にディレクトリ情報を含める（重複を避けるため）
                                    unique_slide_id = f"{input_dir.name}_{img_file.stem}"
                                    result = self.process_single_image_with_id(img_file, label, unique_slide_id)
                                    if result:
                                        processed_data.append(result)
                                except Exception as e:
                                    print(f"[SAVE ERROR] {img_file}: {e}")
                    else:
                        print(f"[WARNING] Subdirectory {subdir} not found in {input_dir}")
            else:
                # 単一ディレクトリまたはパターンベースのラベリング
                image_files = sorted([
                    f for f in input_dir.iterdir() if f.suffix.lower() in image_extensions
                ], key=lambda p: p.name.lower())
                
                if not image_files:
                    print(f"[WARNING] No image files found in {input_dir}")
                    continue
                
                print(f"  Found {len(image_files)} image files")
                
                for img_file in image_files:
                    # ラベル決定の優先順位
                    label = dir_label if dir_label is not None else 0  # ディレクトリラベルを優先
                    
                    if label_mapping and dir_label is None:
                        # パターンベースのラベリング
                        for pattern, lbl in label_mapping.items():
                            import fnmatch
                            if fnmatch.fnmatch(img_file.name, pattern):
                                label = lbl
                                break
                    try:
                        # ファイル名にディレクトリ情報を含める（重複を避けるため）
                        unique_slide_id = f"{input_dir.name}_{img_file.stem}"
                        result = self.process_single_image_with_id(img_file, label, unique_slide_id)
                        if result:
                            processed_data.append(result)
                    except Exception as e:
                        print(f"[SAVE ERROR] {img_file}: {e}")
        
        return processed_data
    
    def process_single_image_with_id(self, image_path, label, slide_id):
        """指定されたスライドIDで単一画像を処理"""
        print(f"Processing: {image_path} (ID: {slide_id})")
        
        features, coords = self.extract_patches_and_features(image_path)
        
        if features is None or len(features) == 0:
            print(f"[SKIP] {image_path} - no patches extracted")
            # メモリクリーンアップ
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None
        
        # インスタンスラベル（各パッチに同じラベルを割り当て）
        inst_label = np.full(features.shape[0], label, dtype=np.int32)
        
        # 保存（patch_features.pyと同じ形式）
        output_path = self.output_dir / f"{slide_id}_20x.npy"
        np.save(output_path, {
            "feature": features,
            "index": coords,
            "inst_label": inst_label,
            "meta": {"backbone": self.backbone, "feature_dim": int(self.feature_dim)}
        })
        
        print(f"[SAVED] {output_path.name} → {features.shape}, inst_label.shape={inst_label.shape}")
        
        # メモリクリーンアップ
        del features, coords, inst_label
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return slide_id, label
    
    def create_csv(self, processed_data, output_csv_path, balance_classes=False, target_samples=None, target_labels=None):
        """データセット用のCSVファイルを作成（バランシング機能付き）
        
        Args:
            processed_data: [(slide_id, label), ...] の形式のデータ
            output_csv_path: 出力CSVファイルパス
            balance_classes: クラスバランシングを有効にするか
            target_samples: ラベル別の目標サンプル数 {label: count, ...}
            target_labels: ラベル名ベースの目標サンプル数 {'nilm': 30, 'hsil': 25, ...}
        """
        df = pd.DataFrame(processed_data, columns=['slide_id', 'label'])
        
        # case_idを追加（slide_idと同じ値）
        df['case_id'] = df['slide_id']
        
        # 列の順序を調整
        df = df[['slide_id', 'case_id', 'label']]
        
        print(f"Dataset before balancing:")
        print(df['label'].value_counts().sort_index())
        
        # バランシング処理
        if balance_classes:
            df = self._balance_dataset(df, target_samples, target_labels)
        
        df.to_csv(output_csv_path, index=False)
        print(f"CSV file created: {output_csv_path}")
        print(f"Final dataset summary:")
        print(df['label'].value_counts().sort_index())
        
        return df
    
    def _balance_dataset(self, df, target_samples=None, target_labels=None):
        """データセットのバランシング処理"""
        print("Applying class balancing...")
        
        # ラベル名から数値へのマッピング
        label_name_to_number = {
            'nilm': 0, 'normal': 0,
            'hsil': 1, 'abnormal': 1,
            'lsil': 2, 'scc': 3
        }
        
        # target_labelsをtarget_samplesに変換
        final_target_samples = {}
        if target_labels:
            for label_name, count in target_labels.items():
                if label_name.lower() in label_name_to_number:
                    label_number = label_name_to_number[label_name.lower()]
                    final_target_samples[label_number] = count
                    print(f"  {label_name.upper()} (label {label_number}): target {count} samples")
        
        # target_samplesが直接指定されている場合はそれを使用
        if target_samples:
            final_target_samples.update(target_samples)
        
        # バランシング実行
        if final_target_samples:
            # 固定サンプル数でバランシング
            balanced_dfs = []
            for label, target_count in final_target_samples.items():
                if label in df['label'].values:
                    label_df = df[df['label'] == label]
                    available_count = len(label_df)
                    
                    if available_count >= target_count:
                        # ダウンサンプリング
                        sampled_df = label_df.sample(n=target_count, random_state=42)
                        balanced_dfs.append(sampled_df)
                        print(f"  Label {label}: {available_count} → {target_count} samples (downsampled)")
                    else:
                        # 利用可能な全サンプルを使用
                        balanced_dfs.append(label_df)
                        print(f"  Label {label}: {available_count} samples (all available, target was {target_count})")
                else:
                    print(f"  Warning: Label {label} not found in dataset")
            
            # 指定されていないラベルも含める
            specified_labels = set(final_target_samples.keys())
            all_labels = set(df['label'].unique())
            unspecified_labels = all_labels - specified_labels
            
            for label in unspecified_labels:
                label_df = df[df['label'] == label]
                balanced_dfs.append(label_df)
                print(f"  Label {label}: {len(label_df)} samples (not specified, using all)")
            
            balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        else:
            # デフォルト: 最小クラスサイズに合わせる
            min_count = df['label'].value_counts().min()
            balanced_dfs = []
            
            for label in df['label'].unique():
                label_df = df[df['label'] == label]
                if len(label_df) > min_count:
                    sampled_df = label_df.sample(n=min_count, random_state=42)
                    balanced_dfs.append(sampled_df)
                    print(f"  Label {label}: {len(label_df)} → {min_count} samples")
                else:
                    balanced_dfs.append(label_df)
                    print(f"  Label {label}: {len(label_df)} samples (no change)")
            
            balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        
        return balanced_df.reset_index(drop=True)

def main():
    parser = argparse.ArgumentParser(description='Process custom images for PAMIL (based on patch_features.py)')
    parser.add_argument('--input_dirs', nargs='+', required=True, 
                       help='Input directories containing images (can specify multiple)')
    parser.add_argument('--output_dir', required=True, help='Output directory for features')
    parser.add_argument('--csv_output', required=True, help='Output CSV file path')
    parser.add_argument('--patch_size', type=int, default=512, help='Patch size (default: 512)')
    parser.add_argument('--feature_dim', type=int, default=1024, help='Feature dimension (default: 1024)')
    parser.add_argument('--use_deform_aspp', action='store_true', default=False,
                        help='Use Deformable ASPP head on top of ResNet backbone for feature extraction')
    parser.add_argument('--aspp_out_channels', type=int, default=256,
                        help='DeformASPP output channels (default: 256)')
    parser.add_argument('--aspp_steps', type=int, default=3,
                        help='Number of iterative offset steps in DeformASPP (default: 3)')
    parser.add_argument('--backbone', type=str, default='resnet50',
                        help='Backbone for feature extraction: resnet50, resnet101, efficientnet_b0, convnext_tiny, convnext_base, virchow2 (DINOv2)')
    # 背景/低コントラストフィルタ
    parser.add_argument('--min_tissue_ratio', type=float, default=0.0,
                        help='Skip patches whose estimated tissue ratio is below this threshold (e.g., 0.25)')
    parser.add_argument('--min_luma_std', type=float, default=0.0,
                        help='Skip low-contrast patches with luminance std below this (e.g., 12.0)')
    
    ### Class balancing arguments
    parser.add_argument('--balance_classes', action='store_true', default=False,
                        help='Enable class balancing to achieve specified sample counts')
    parser.add_argument('--target_samples_0', type=int, default=None,
                        help='Fixed number of samples for class 0 (overrides other settings)')
    parser.add_argument('--target_samples_1', type=int, default=None,
                        help='Fixed number of samples for class 1 (overrides other settings)')
    parser.add_argument('--target_samples_2', type=int, default=None,
                        help='Fixed number of samples for class 2 (overrides other settings)')
    parser.add_argument('--target_samples_3', type=int, default=None,
                        help='Fixed number of samples for class 3 (overrides other settings)')
    
    ### Label-based class balancing arguments (more intuitive)
    parser.add_argument('--target_samples_nilm', type=int, default=None,
                        help='Fixed number of samples for NILM class (cervical dataset)')
    parser.add_argument('--target_samples_hsil', type=int, default=None,
                        help='Fixed number of samples for HSIL class (cervical dataset)')
    parser.add_argument('--target_samples_lsil', type=int, default=None,
                        help='Fixed number of samples for LSIL class (cervical dataset)')
    parser.add_argument('--target_samples_scc', type=int, default=None,
                        help='Fixed number of samples for SCC class (cervical dataset)')
    parser.add_argument('--target_samples_normal', type=int, default=None,
                        help='Fixed number of samples for normal class (binary classification)')
    parser.add_argument('--target_samples_abnormal', type=int, default=None,
                        help='Fixed number of samples for abnormal class (binary classification)')
    
    args = parser.parse_args()
    
    # プロセッサを初期化（複数ディレクトリ対応）
    processor = CustomImageProcessor(
        input_dirs=args.input_dirs,
        output_dir=args.output_dir,
        patch_size=args.patch_size,
        feature_dim=args.feature_dim,
        backbone=args.backbone,
        use_deform_aspp=args.use_deform_aspp,
        aspp_out_channels=args.aspp_out_channels,
        aspp_steps=args.aspp_steps,
        min_tissue_ratio=args.min_tissue_ratio,
        min_luma_std=args.min_luma_std
    )
    
    # ラベルマッピングを設定（実際の使用例）
    # 以下から適切な方法を選択してください
    
    # === 方法1: ディレクトリパスベース ===
    # 各ディレクトリに異なるラベルを割り当て
    # label_mapping = {
    #     '/data/normal_images': 0,
    #     '/data/tumor_images': 1,
    #     '/data/suspicious': 2
    # }
    
    # === 方法2: ディレクトリ名ベース ===
    # ディレクトリの最後の名前でラベルを決定
    # label_mapping = {
    #     'normal': 0,
    #     'tumor': 1,
    #     'suspicious': 2,
    #     'benign': 0,
    #     'malignant': 1
    # }
    
    # === 方法3: サブディレクトリベース ===
    # 各input_dirの下のサブディレクトリでラベルを決定
    # label_mapping = {
    #     'class_0': 0,
    #     'class_1': 1,
    #     'normal': 0,
    #     'abnormal': 1
    # }
    
    # === 方法4: ファイル名パターンベース ===
    # ファイル名のパターンでラベルを決定
    # label_mapping = {
    #     '*normal*': 0,
    #     '*tumor*': 1,
    #     '*_n_*': 0,
    #     '*_t_*': 1,
    #     'benign_*': 0,
    #     'malignant_*': 1
    # }
    
    # === 方法5: 混合方式 ===
    # ディレクトリとファイル名パターンを組み合わせ
    # label_mapping = {
    #     'batch1': 0,     # batch1ディレクトリは全てラベル0
    #     '*_tumor_*': 1,  # tumor含むファイルはラベル1
    #     '*_normal_*': 0  # normal含むファイルはラベル0
    # }
    
    # デフォルト: ラベルマッピングなし（全てラベル0、後でCSV編集）
    label_mapping = {
        'NILM': 0,
        'HSIL-tiffs': 1,
        'LSIL-tiffs': 2,
        'SCC-tiff': 3,
        'NILM_re-tiff': 0,
        'HSIL_re-tiff': 1,
        'LSIL_re-tiff': 2
    }
    
    # === 実際に使用する場合は上記のコメントアウトを外して設定 ===
    
    print("=== Custom Image Processing (patch_features.py style) ===")
    print(f"Input directories: {args.input_dirs}")
    print(f"Output directory: {args.output_dir}")
    print(f"Patch size: {args.patch_size}")
    print(f"Feature dimension: {args.feature_dim}")
    print(f"Using device: {processor.device}")
    print()
    
    print("Processing images from multiple directories...")
    processed_data = processor.process_directory(label_mapping)
    
    if processed_data:
        print(f"\nProcessed {len(processed_data)} images successfully")
        
        # バランシング設定の準備
        target_samples = None
        target_labels = None
        
        if args.balance_classes:
            # ラベル名ベースの設定を優先
            label_args = {
                'nilm': args.target_samples_nilm,
                'hsil': args.target_samples_hsil,
                'lsil': args.target_samples_lsil,
                'scc': args.target_samples_scc,
                'normal': args.target_samples_normal,
                'abnormal': args.target_samples_abnormal
            }
            
            # None以外の値があればラベル名ベースを使用
            if any(v is not None for v in label_args.values()):
                target_labels = {k: v for k, v in label_args.items() if v is not None}
                print(f"Using label-based balancing: {target_labels}")
            else:
                # クラス番号ベースの設定をフォールバック
                class_args = {
                    0: args.target_samples_0,
                    1: args.target_samples_1,
                    2: args.target_samples_2,
                    3: args.target_samples_3
                }
                target_samples = {k: v for k, v in class_args.items() if v is not None}
                if target_samples:
                    print(f"Using class number-based balancing: {target_samples}")
        
        df = processor.create_csv(processed_data, args.csv_output, 
                                 balance_classes=args.balance_classes,
                                 target_samples=target_samples,
                                 target_labels=target_labels)
        print(f"\nFeature extraction completed!")
        print(f"Features saved to: {args.output_dir}")
        print(f"Dataset CSV saved to: {args.csv_output}")
    else:
        print("\nNo images were processed successfully")
        print("Please check:")
        print("1. Input directories exist and contain images")
        print("2. Label mapping is correctly configured")
        print("3. Images are in supported formats (jpg, png, tif, etc.)")

def example_usage():
    """使用例を表示"""
    print("\n=== CORRECT Usage Examples ===")
    
    print("\n1. Basic usage with two directories:")
    print("python custom_image_processor.py \\")
    print("    --input_dirs /path/to/dir1 /path/to/dir2 \\")
    print("    --output_dir ./features \\")
    print("    --csv_output ./dataset.csv")
    
    print("\n2. Real example with HSIL/LSIL data:")
    print("python custom_image_processor.py \\")
    print("    --input_dirs '/data1/Takaguchi/PAMIL-main/PAMIL_multi_class/datasets/HSIL/HSIL-tiffs' '/data1/Takaguchi/PAMIL-main/PAMIL_multi_class/datasets/LSIL/LSIL-tiffs' \\")
    print("    --output_dir ./patch_features \\")
    print("    --csv_output ./dataset.csv")
    
    print("\n3. With class balancing (label-based - recommended):")
    print("python custom_image_processor.py \\")
    print("    --input_dirs /path/to/data \\")
    print("    --output_dir ./features \\")
    print("    --csv_output ./dataset.csv \\")
    print("    --balance_classes \\")
    print("    --target_samples_nilm 30 \\")
    print("    --target_samples_hsil 25 \\")
    print("    --target_samples_lsil 20")
    
    print("\n4. Binary classification with balancing:")
    print("python custom_image_processor.py \\")
    print("    --input_dirs /path/to/data \\")
    print("    --output_dir ./features \\")
    print("    --csv_output ./dataset.csv \\")
    print("    --balance_classes \\")
    print("    --target_samples_normal 40 \\")
    print("    --target_samples_abnormal 40")
    
    print("\n5. Class number-based balancing (fallback):")
    print("python custom_image_processor.py \\")
    print("    --input_dirs /path/to/data \\")
    print("    --output_dir ./features \\")
    print("    --csv_output ./dataset.csv \\")
    print("    --balance_classes \\")
    print("    --target_samples_0 30 \\")
    print("    --target_samples_1 25 \\")
    print("    --target_samples_2 20 \\")
    print("    --target_samples_3 15")
    
    print("\n6. Custom parameters with balancing:")
    print("python custom_image_processor.py \\")
    print("    --input_dirs /data/images \\")
    print("    --output_dir ./features \\")
    print("    --csv_output ./dataset.csv \\")
    print("    --patch_size 256 \\")
    print("    --feature_dim 512 \\")
    print("    --balance_classes \\")
    print("    --target_samples_nilm 35")
    
    print("\n=== Balancing Options ===")
    print("Label-based (recommended):")
    print("  --target_samples_nilm N     # NILM (normal) samples")
    print("  --target_samples_hsil N     # HSIL samples")
    print("  --target_samples_lsil N     # LSIL samples")
    print("  --target_samples_normal N   # Normal samples (binary)")
    print("  --target_samples_abnormal N # Abnormal samples (binary)")
    print("\nClass number-based (fallback):")
    print("  --target_samples_0 N        # Class 0 samples")
    print("  --target_samples_1 N        # Class 1 samples")
    print("  --target_samples_2 N        # Class 2 samples")
    print("  --target_samples_3 N        # Class 3 samples")
    
    print("\n=== Important Notes ===")
    print("- Use --input_dirs (plural) not --input_dir")
    print("- Provide at least one input directory")
    print("- Use quotes around paths with spaces")
    print("- All three arguments are required: --input_dirs, --output_dir, --csv_output")
    print("- Edit the label_mapping in the script before running")
    print("- Label-based balancing takes priority over class number-based")
    
    print("\n=== Quick Test Command ===")
    print("python custom_image_processor.py --input_dirs . --output_dir ./test_features --csv_output ./test.csv")

if __name__ == "__main__":
    import sys

    # 引数なし、または --help の場合は使用例を表示
    if len(sys.argv) == 1:
        print("Error: Missing required arguments")
        example_usage()
        sys.exit(1)
    elif '--help' in sys.argv or '-h' in sys.argv:
        # 通常のヘルプメッセージに加えて使用例も表示
        import argparse
        parser = argparse.ArgumentParser(description='Process custom images for PAMIL (based on patch_features.py)')
        parser.add_argument('--input_dirs', nargs='+', required=True,
                            help='Input directories containing images (can specify multiple)')
        parser.add_argument('--output_dir', required=True, help='Output directory for features')
        parser.add_argument('--csv_output', required=True, help='Output CSV file path')
        parser.add_argument('--patch_size', type=int, default=512, help='Patch size (default: 512)')
        parser.add_argument('--feature_dim', type=int, default=1024, help='Feature dimension (default: 1024)')
        parser.add_argument('--use_deform_aspp', action='store_true', default=False,
                            help='Use Deformable ASPP head on top of ResNet backbone for feature extraction')
        parser.add_argument('--aspp_out_channels', type=int, default=256,
                            help='DeformASPP output channels (default: 256)')
        parser.add_argument('--aspp_steps', type=int, default=3,
                            help='Number of iterative offset steps in DeformASPP (default: 3)')
        parser.add_argument('--backbone', type=str, default='resnet50',
                    help='Backbone for feature extraction: resnet50, resnet101, efficientnet_b0, convnext_tiny, convnext_base')
        parser.add_argument('--min_tissue_ratio', type=float, default=0.0,
                            help='Skip patches whose estimated tissue ratio is below this threshold (e.g., 0.25)')
        parser.add_argument('--min_luma_std', type=float, default=0.0,
                            help='Skip low-contrast patches with luminance std below this (e.g., 12.0)')
        parser.print_help()
        example_usage()
        sys.exit(0)

    try:
        main()
    except SystemExit as e:
        # argparse エラーの場合
        if e.code != 0:
            print("\n" + "="*50)
            example_usage()
            print("\nCommon mistakes:")
            print("- Make sure to use --input_dirs (plural) not --input_dir")
            print("- Provide at least one input directory")
            print("- Use quotes around paths with spaces")
            print("- All required arguments must be provided")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
