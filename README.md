# PAMIL（改良版）
## 子宮頸癌細胞診支援のためのプロトタイプ注意機構ベース多重インスタンス学習

本リポジトリは、MICCAI 2024 で発表された **PAMIL**（Prototype Attention-based Multiple Instance Learning）をベースに、**複数の注意機構（マルチヘッドアテンション）** および **学習可能な温度関数** を導入した改良実装です。卒業論文の研究成果として公開しています。

---

## 研究概要

細胞診では、子宮頸部から採取した細胞をスライド上で観察し、前癌細胞や癌細胞を検出することで診断を行います。日本では1万人受診しても癌細胞を含む標本は2%未満であり、検査時間の大半が正常標本の観察に費やされています。

本研究では、PAMILを細胞診支援システムに応用し、以下の2点を改良しました。

### 改良点

**1. 複数の注意機構（Multi-Head Attention）**
- 元のPAMILは単一の注意機構のみで、多様な細胞形態の特徴を同時に捉えることが難しかった
- 複数のアテンションヘッドを導入することで、標本内の多様なパターンや局所的特徴を異なる視点から同時に抽出できるようにした

**2. 学習可能な温度関数（Learnable Temperature）**
- パッチとプロトタイプの類似度を制御する仕組みが不十分だった課題を解決
- 各アテンションヘッドに学習可能な温度パラメータを持たせることで、プロトタイプへの重み付けを柔軟に制御し、微妙な異常と明確な異常の両方を効率的に検出できるようにした

---

## ベース論文

> **PAMIL: Prototype Attention-based Multiple Instance Learning for Whole Slide Image Classification**
> MICCAI 2024

---

## プロジェクト構成

```
PAMIL_multi_class/
├── main.py                        # 学習・評価の実行スクリプト
├── clustering.py                  # プロトタイプの初期化（クラスタリング）
├── custom_image_processor.py      # 画像前処理
├── models/
│   ├── model_multihead_attention.py   # 改良モデル（マルチヘッド＋温度関数）
│   └── model_protoattention.py        # ベースPAMILモデル
├── datasets/
│   ├── dataset_generic_npy.py     # .npy形式の特徴量データセット
│   └── dataset_generic.py
└── utils/
    ├── core_utils.py              # 学習ループ
    ├── eval_utils.py              # 評価指標
    ├── utils.py                   # 共通ユーティリティ
    ├── train_utils.py             # 学習補助関数
    ├── visualization.py           # アテンションマップ可視化
    └── file_utils.py
```

---

## 使い方

### 1. データセットの準備

パッチ特徴量を `.npy` ファイルとして保存してください（キー: `feature`）。

CSVファイルでラベルを管理します：

| 列名 | 内容 |
|------|------|
| `case_id` | サンプルのMD5ハッシュ |
| `slide_id` | スライドコード |
| `label` | クラスラベル（多クラス分類の場合は整数） |

### 2. プロトタイプの初期化

```bash
python clustering.py
```

ハイパーパラメータはスクリプト内で設定してください。

### 3. 学習の実行

```bash
python main.py \
  --data_root_dir /path/to/features \
  --split_dir /path/to/splits \
  --results_dir /path/to/results \
  --model_type PAMIL \
  --k 5
```

---

## 動作環境

- Python 3.8+
- PyTorch
- NumPy, pandas, scikit-learn

---

## 注意事項

- 本実装は研究目的のものです
- 学習データ（病理画像・特徴量ファイル）は含まれていません