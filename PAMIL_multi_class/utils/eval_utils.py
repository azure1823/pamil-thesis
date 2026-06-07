import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
# from models.model_sqmil import SQMIL_NIC
from models.model_protoattention import PAMIL


import pdb
import os
import pandas as pd
from utils.utils import *
from utils.core_utils import Accuracy_Logger
from sklearn.metrics import roc_auc_score, roc_curve, auc, accuracy_score, classification_report
from sklearn.metrics import auc as calc_auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional

def save_attention_scores(model, loader, save_dir: str, patch_size: int, mode: str = 'pred', verbose: bool=False):
    """最小構成: main.py などから呼び出し、各スライドの attention と座標、similarity score を npz 保存する。

    保存内容: slide_id, coords, attention(選択ベクトル), attention_all(全クラス), similarity_scores, pred_class
    mode: 'pred' 予測クラスの softmax attention / 'mean' クラス平均 attention
    """
    import torch, os
    os.makedirs(save_dir, exist_ok=True)
    device = next(model.parameters()).device
    model.eval()
    for data, label, cors, inst_label, slide_id in loader:
        slide_id = slide_id[0] if isinstance(slide_id, (list, tuple)) else slide_id
        data = data.to(device)
        with torch.no_grad():
            _, Y_prob, Y_hat, inst_dict = model(data)
        A_raw = inst_dict['A_raw']  # (c,N)
        A = torch.softmax(A_raw, dim=1)  # (c,N)
        # similarity scores (proto_A) を取得 - プロトタイプとパッチの類似度
        proto_A = inst_dict['proto_A']  # (N,P) - N個のパッチ × P個のプロトタイプ
        
        if mode == 'pred':
            vec = A[int(Y_hat.item())]
        elif mode == 'mean':
            vec = A.mean(dim=0)
        else:
            raise ValueError('mode must be pred or mean')
        # --- 座標抽出強化 ---
        coords_clean = []
        # 1) もし cors 自体が numpy 配列で (N,2) なら一括処理
        try:
            if isinstance(cors, np.ndarray) and cors.ndim == 2 and cors.shape[1] == 2:
                coords_arr = cors.astype(np.int32)
            else:
                # DataLoader から来る型を正規化 (list / tuple / tensor / nested)
                if hasattr(cors, 'detach'):
                    try:
                        cors = cors.detach().cpu().numpy()
                    except Exception:
                        pass
                # 2) 再度 numpy になったか確認
                if isinstance(cors, np.ndarray) and cors.ndim == 2 and cors.shape[1] == 2:
                    coords_arr = cors.astype(np.int32)
                else:
                    # 3) イテラブルとして要素ごとに処理
                    for c in cors:
                        # tensor -> to list
                        if hasattr(c, 'detach'):
                            try:
                                c = c.detach().cpu().numpy()
                            except Exception:
                                c = c.item() if hasattr(c, 'item') else c
                        # numpy 行ベクトル
                        if isinstance(c, np.ndarray):
                            if c.shape == (2,):
                                coords_clean.append((int(c[0]), int(c[1])))
                                continue
                            if c.ndim == 2 and c.shape[1] == 2:
                                # (M,2) をそのまま展開
                                for r in c:
                                    coords_clean.append((int(r[0]), int(r[1])))
                                continue
                        if isinstance(c, (list, tuple)) and len(c) == 2:
                            coords_clean.append((int(c[0]), int(c[1])))
                        elif isinstance(c, str):
                            s = c.replace('(', '').replace(')', '').replace(',', ' ').replace('_',' ')
                            parts = [p for p in s.split() if p]
                            if len(parts) == 2:
                                try:
                                    coords_clean.append((int(float(parts[0])), int(float(parts[1]))))
                                except Exception:
                                    if verbose:
                                        print(f"[parse-skip] {parts} -> int 変換失敗")
                    coords_arr = np.array(coords_clean, dtype=np.int32) if coords_clean else np.zeros((0,2), dtype=np.int32)
        except Exception as e:
            if verbose:
                print(f"[WARN] coords parse fallback error slide={slide_id}: {e}")
            coords_arr = np.zeros((0,2), dtype=np.int32)
        if coords_arr.shape[0] == 0:
            print(f"[WARN] save_attention_scores: coords empty for slide {slide_id} (len(att)={len(vec)})")
        np.savez_compressed(
            os.path.join(save_dir, f"{slide_id}_attention.npz"),
            slide_id=slide_id,
            coords=coords_arr,
            attention=vec.detach().cpu().numpy().astype('float32'),
            attention_all=A.detach().cpu().numpy().astype('float32'),
            similarity_scores=proto_A.detach().cpu().numpy().astype('float32'),  # (N,P) プロトタイプとの類似度
            pred_class=int(Y_hat.item()),
            patch_size=patch_size
        )
    print(f"[save_attention_scores] Saved attention npz to {save_dir}")

def initiate_model(args, ckpt_path, cur):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('Init Model')    
    
    # define the model for PAMIL
    model_dict = {"dropout": args.drop_out, 'n_classes': args.n_classes}
    
    if args.model_size is not None and args.model_type != 'mil':
        model_dict.update({"size_arg": args.model_size})
    
    if args.model_type in ['PAMIL']:
        model_dict.update({'n_protos': args.num_protos})
        model_dict.update({'proto_path': os.path.join(args.proto_path, f'{args.task}_{args.num_protos}_{cur}', f'train_instance_feats_proto.npy')})
        model_dict.update({'proto_pred': args.proto_pred})
        model_dict.update({'proto_weight': args.proto_weight})
        model_dict.update({'inst_pred': args.inst_pred})
        model_dict.update({'k_sample': args.k_sample})
        model = PAMIL(**model_dict)
    else:
        raise NotImplementedError
    
    print_network(model)

    ckpt = torch.load(ckpt_path)
    ckpt_clean = {}
    for key in ckpt.keys():
        if 'instance_loss_fn' in key:
            continue
        ckpt_clean.update({key.replace('.module', ''):ckpt[key]})
    model.load_state_dict(ckpt_clean, strict=True)

    model.to(device)
    model.eval()
    return model

def eval_(dataset, args, ckpt_path, cur):
    print(ckpt_path)
    model = initiate_model(args, ckpt_path, cur)
    
    print('Init Loaders')
    loader = get_simple_loader(dataset)
    patient_results, test_error, auc, df, _, df_inst = summary(model, loader, args)
    print('test_error: ', test_error)
    print('auc: ', auc)
    return model, patient_results, test_error, auc, df, df_inst

def summary(model, loader, args):
    n_classes = args.n_classes
    model_type = args.model_type
    
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    model.eval()
    test_loss = 0.
    test_error = 0.
    all_inst_label = []
    all_slide_ids = []
    all_inst_score = []
    all_inst_pred = []
    
    all_inst_score_pos = []
    all_inst_score_neg = []
    
    inst_probs = [[] for _ in range(n_classes+1)]
    inst_preds = [[] for _ in range(n_classes+1)]
    inst_binary_labels = [[] for _ in range(n_classes+1)]
    
    pos_accs_each_wsi = [[] for _ in range(n_classes)]
    neg_accs_each_wsi = []

    all_probs = np.zeros((len(loader), n_classes))
    all_labels = np.zeros((len(loader)))
    all_preds = np.zeros((len(loader)))

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}
        
    for batch_idx, (data, label, cors, inst_label, slide_id) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        slide_id = slide_id[0]
        index_label = torch.nonzero(label.squeeze(0)).to(device)
        logits, Y_prob, Y_hat, instance_dict = model(data, inst_pred=args.inst_pred, label=label)
        Y_prob = Y_prob.squeeze(0)
        # inst_label = inst_label[0]
        score = instance_dict['A_raw'].T
        
        if inst_label!=[] and sum(inst_label)!=0:
            all_slide_ids += [os.path.join(slide_id, f"{cor}") for cor in cors]  # specific for lung and renal
            inst_label = [1 if patch_label!=0 else 0 for patch_label in inst_label] # 单标签多分类只考虑 normal vs cancer
            all_inst_label += inst_label
            inst_score = score.detach().cpu().numpy()
            inst_score = inst_score[:, Y_hat]
            inst_score = inst_score.squeeze()
            inst_score = list((inst_score-inst_score.min())/max((inst_score.max()-inst_score.min()), 1e-10))
            inst_pred = [1 if i>0.5 else 0 for i in inst_score]
            
            all_inst_score += inst_score
            all_inst_pred += inst_pred
        
        probs = Y_prob.detach().cpu().numpy()
        acc_logger.log(Y_hat, label)
        all_probs[batch_idx] = probs
        all_labels[batch_idx] = label.item()
        all_preds[batch_idx] = Y_hat.item()

        patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'prob': probs, 
                                        'label': torch.nonzero(label.squeeze()).squeeze().cpu().numpy()}})
        error = calculate_error(Y_hat, label)
        test_error += error
    del data
    test_error /= len(loader)
    
    # calculate inst_auc and inst_acc
    inst_auc = roc_auc_score(all_inst_label, all_inst_score)
    print("inst level aucroc: %f" % inst_auc)
    inst_acc = accuracy_score(all_inst_label, all_inst_pred)
    
    print(classification_report(all_inst_label, all_inst_pred, zero_division=1))

    aucs = []
    
    if n_classes == 2:
        binary_labels = label_binarize(all_labels, classes=[0,1,2])[:,:n_classes]
    else:
        binary_labels = label_binarize(all_labels, classes=[i for i in range(n_classes)])
        
    for class_idx in range(n_classes):
        if class_idx in all_labels:
            fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
            aucs.append(calc_auc(fpr, tpr))
        else:
            aucs.append(float('nan'))

    auc_score = np.nanmean(np.array(aucs))

    results_dict = {'slide_id': slide_ids, 'Y': all_labels, 'Y_hat': all_preds}
    for c in range(args.n_classes):
        results_dict.update({'p_{}'.format(c): all_probs[:,c]})
    df = pd.DataFrame(results_dict)

    df_inst = pd.DataFrame([all_slide_ids, all_inst_label, all_inst_score,all_inst_pred]).T
    df_inst.columns = ['filename', 'label', 'prob', 'pred']
    
    return patient_results, test_error, [auc_score, inst_auc, inst_acc], df, acc_logger, df_inst
