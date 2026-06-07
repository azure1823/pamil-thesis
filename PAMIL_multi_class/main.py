from __future__ import print_function

import argparse
import pdb
import os
import math

# internal imports
from utils.file_utils import save_pkl, load_pkl
from utils.utils import *
from utils.core_utils import train

from datasets.dataset_generic_npy import Generic_MIL_Dataset, Generic_Split


# pytorch imports
import torch
from torch.utils.data import DataLoader, sampler
import torch.nn as nn
import torch.nn.functional as F

import pandas as pd
import numpy as np

os.environ['CUDA_VISIBLE_DEVICES'] = '2'


def main(args):
    global device  # ensure we use the globally defined device without creating a local shadow
    # create results directory if necessary
    if not os.path.isdir(args.results_dir):
        os.mkdir(args.results_dir)

    if args.k_start == -1:
        start = 0
    else:
        start = args.k_start
    if args.k_end == -1:
        end = args.k
    else:
        end = args.k_end

    all_test_auc = []
    all_val_auc = []
    all_test_acc = []
    all_val_acc = []
    all_test_iauc = []
    all_val_iauc = []
    folds = np.arange(start, end)
    
    # optional in-memory storage
    attention_memory = {}

    for i in folds:
            
        seed_torch(args.seed)
        if args.model_type in ['clam_sb', 'clam_mb', 'PAMIL']:
            train_dataset, val_dataset, test_dataset = dataset.return_splits(from_id=False, 
                csv_path='{}/splits_{}.csv'.format(args.split_dir, i))

            # Optional: move a portion of validation into test (stratified) per request
            if getattr(args, 'repartition_val_to_test', False) and val_dataset is not None:
                def _stratified_move(val_ds, test_ds, ratio, seed):
                    import pandas as _pd
                    rng = np.random.RandomState(seed)
                    val_df = val_ds.slide_data.copy()
                    # per-class sample counts to move
                    move_idx_list = []
                    for cls, grp in val_df.groupby('label'):
                        n = len(grp)
                        k = int(np.floor(n * ratio))
                        if k <= 0 and n > 1:
                            k = 1  # ensure at least 1 moves when possible
                        if k > 0:
                            move_idx_list.append(grp.sample(n=k, random_state=seed).index)
                    if move_idx_list:
                        move_idx = move_idx_list[0]
                        for extra in move_idx_list[1:]:
                            move_idx = move_idx.union(extra)
                        move_df = val_df.loc[move_idx].reset_index(drop=True)
                        remain_df = val_df.drop(move_idx).reset_index(drop=True)
                    else:
                        move_df = val_df.iloc[0:0].copy()
                        remain_df = val_df.copy()

                    # compose new test df (append if existing test set present)
                    if test_ds is not None:
                        test_df = _pd.concat([test_ds.slide_data.copy(), move_df], ignore_index=True)
                    else:
                        test_df = move_df

                    new_val = Generic_Split(remain_df, data_dir=val_ds.data_dir, data_mag=val_ds.data_mag, num_classes=val_ds.num_classes)
                    new_test = Generic_Split(test_df, data_dir=val_ds.data_dir, data_mag=val_ds.data_mag, num_classes=val_ds.num_classes)
                    print(f"[INFO] Repartitioned val→test: moved {len(move_df)} of {len(val_df)} (ratio={ratio})")
                    return new_val, new_test

                val_dataset, test_dataset = _stratified_move(val_dataset, test_dataset, args.val_to_test_ratio, args.seed)
            datasets = (train_dataset, val_dataset, test_dataset)
            results, test_auc, val_auc, test_acc, val_acc, test_iauc, val_iauc = train(datasets, i, args)
        all_test_auc.append(test_auc)
        all_val_auc.append(val_auc)
        all_test_acc.append(test_acc)
        all_val_acc.append(val_acc)
        all_test_iauc.append(test_iauc)
        all_val_iauc.append(val_iauc)
        #write results to pkl
        filename = os.path.join(args.results_dir, 'split_{}_results.pkl'.format(i))
        save_pkl(filename, results)
        # --- Attention collection / NPZ export for selected splits (train/val/test) ---
        if (args.collect_attention_in_memory or getattr(args, 'save_attention', False)) and args.model_type in ['PAMIL']:
            try:
                from datasets.dataset_generic_npy import get_split_loader
                if getattr(args, 'save_attention', False):
                    from utils.eval_utils import save_attention_scores

                train_dataset, val_dataset, test_dataset = dataset.return_splits(from_id=False,
                    csv_path='{}/splits_{}.csv'.format(args.split_dir, i))

                # parse splits
                splits_arg = args.save_attention_splits.lower()
                if splits_arg == 'all':
                    target_splits = ['train', 'val', 'test']
                else:
                    target_splits = [s.strip() for s in splits_arg.split(',') if s.strip() in ['train','val','test']]
                if not target_splits:
                    print(f"[WARN] No valid splits specified for attention export (arg={args.save_attention_splits}); skip.")
                    target_splits = []

                # get model reference
                if isinstance(results, dict) and 'model' in results:
                    model_for_att = results['model']
                else:
                    ckpt_path = os.path.join(args.results_dir, f's_{i}_checkpoint.pt')
                    if os.path.isfile(ckpt_path):
                        # Prefer safe weights-only loading when available (suppresses FutureWarning and is safer)
                        try:
                            state = torch.load(ckpt_path, map_location=device, weights_only=True)
                        except TypeError:
                            # Older PyTorch without weights_only arg
                            state = torch.load(ckpt_path, map_location=device)
                        # Detect architecture from checkpoint keys
                        keys = list(state.keys()) if isinstance(state, dict) else []
                        is_multihead = any('multihead_attention' in k or 'W_q.weight' in k for k in keys)
                        # Derive head count from checkpoint if available
                        inferred_heads = None
                        for k in keys:
                            if 'multihead_attention.W_q.weight' in k:
                                # shape: [d_model, d_model]; cannot infer heads directly
                                pass
                            if 'multihead_attention.temperature_per_head' in k:
                                t = state[k]
                                if hasattr(t, 'shape') and len(t.shape) == 1:
                                    inferred_heads = t.shape[0]
                                    break
                        # If checkpoint suggests a different head count than provided args, prefer checkpoint
                        if inferred_heads is not None and getattr(args, 'n_heads', None) is not None:
                            if inferred_heads != args.n_heads:
                                print(f"[INFO] Overriding n_heads ({args.n_heads}) with inferred value from checkpoint ({inferred_heads}) for fold {i} export")
                                args.n_heads = inferred_heads

                        # Build common model kwargs
                        mdict = {
                            "dropout": args.drop_out,
                            'n_classes': args.n_classes,
                            'n_protos': args.num_protos,
                            'proto_pred': args.proto_pred,
                            'proto_weight': args.proto_weight,
                            'inst_pred': args.inst_pred,
                            'k_sample': args.k_sample,
                        }
                        if args.drop_out and hasattr(args, 'dropout_rate'):
                            mdict['dropout_rate'] = args.dropout_rate
                        # Try to wire proto_path if available for this fold
                        proto_np = os.path.join(args.proto_path, f'{args.task}_{args.num_protos}_{i}', 'train_instance_feats_proto.npy')
                        if os.path.isfile(proto_np):
                            mdict['proto_path'] = proto_np

                        if is_multihead or getattr(args, 'use_multihead', False):
                            # Multi-Head model
                            from models.model_multihead_attention import PAMIL as _PAMIL_MH
                            # Decide target head count (prefer checkpoint inference)
                            target_heads = inferred_heads if inferred_heads is not None else getattr(args, 'n_heads', None)
                            if target_heads is not None:
                                mdict['n_heads'] = target_heads
                            # Attach multihead-related args when available
                            if hasattr(args, 'head_specialization') and args.head_specialization:
                                mdict['head_specialization'] = args.head_specialization
                            # Temperature vector must match head count; if not, skip and rely on checkpoint/default
                            if hasattr(args, 'head_temperatures') and args.head_temperatures:
                                try:
                                    temps = list(args.head_temperatures)
                                    if target_heads is None or len(temps) == int(target_heads):
                                        mdict['temperature_per_head'] = temps
                                    else:
                                        print(f"[WARN] Provided head_temperatures length ({len(temps)}) != n_heads ({target_heads}); using checkpoint/default temperatures.")
                                except Exception:
                                    pass
                            if hasattr(args, 'cross_bidirectional'):
                                mdict['cross_bidirectional'] = args.cross_bidirectional
                            if hasattr(args, 'cross_merge') and args.cross_merge:
                                mdict['cross_merge'] = args.cross_merge
                            model_for_att = _PAMIL_MH(**mdict).to(device)
                        else:
                            # Single-head model
                            from models.model_protoattention import PAMIL as _PAMIL_SH
                            model_for_att = _PAMIL_SH(**mdict).to(device)

                        # If multi-head and head count differs (e.g., trained with 4 heads, running with 2),
                        # adapt temperature_per_head buffer size before loading to avoid size mismatch.
                        if is_multihead and hasattr(model_for_att.attention_net, 'multihead_attention'):
                            mh = model_for_att.attention_net.multihead_attention
                            if isinstance(state, dict):
                                tkey = 'attention_net.multihead_attention.temperature_per_head'
                                if tkey in state and hasattr(mh, 'temperature_per_head'):
                                    ckpt_temp = state[tkey]
                                    if ckpt_temp.ndim == 1:
                                        n_src = ckpt_temp.shape[0]
                                        n_dst = mh.temperature_per_head.shape[0]
                                        if n_src != n_dst:
                                            # create adapted vector: slice or pad with 1.0
                                            import torch as _torch
                                            if n_src > n_dst:
                                                state[tkey] = ckpt_temp[:n_dst]
                                            else:
                                                pad = _torch.ones(n_dst - n_src, dtype=ckpt_temp.dtype, device=ckpt_temp.device)
                                                state[tkey] = _torch.cat([ckpt_temp, pad], dim=0)

                        # Load weights (be forgiving across minor diffs)
                        missing, unexpected = model_for_att.load_state_dict(state, strict=False)
                        if unexpected:
                            print(f"[WARN] Unexpected keys while loading fold {i}: {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")
                        if missing:
                            print(f"[WARN] Missing keys while loading fold {i}: {missing[:5]}{'...' if len(missing)>5 else ''}")
                        model_for_att.eval()
                    else:
                        print(f"[WARN] checkpoint missing for fold {i}, skip attention export")
                        model_for_att = None

                if model_for_att is not None and target_splits:
                    fold_mem = {} if args.collect_attention_in_memory else None
                    # base dir for NPZ if needed
                    if getattr(args, 'save_attention', False):
                        base_npz_dir = os.path.join(args.results_dir, args.attention_out_dir, f'fold_{i}')
                        os.makedirs(base_npz_dir, exist_ok=True)
                    for split_name in target_splits:
                        ds = {'train': train_dataset, 'val': val_dataset, 'test': test_dataset}[split_name]
                        loader = get_split_loader(ds, testing=False)
                        if getattr(args, 'save_attention', False):
                            split_dir = os.path.join(base_npz_dir, split_name)
                            os.makedirs(split_dir, exist_ok=True)
                            save_attention_scores(model_for_att, loader, split_dir, patch_size=args.patch_size, mode='pred')
                            print(f"[Fold {i}] saved NPZ attention ({split_name}) -> {split_dir}")
                        if args.collect_attention_in_memory:
                            print(f"[Fold {i}] collecting attention in memory ({split_name}) ...")
                        with torch.no_grad():
                            for batch in loader:
                                if len(batch) >= 5:
                                    data, label, cors, inst_label, slide_id = batch[:5]
                                else:
                                    data, label, cors, slide_id = batch[0], batch[1], batch[2], batch[-1]
                                sid = slide_id[0] if isinstance(slide_id, (list, tuple)) else str(slide_id)
                                data = data.to(device)
                                _, Y_prob, Y_hat, inst_dict = model_for_att(data)
                                A_raw = inst_dict['A_raw']
                                A = torch.softmax(A_raw, dim=1)
                                pred_cls = int(Y_hat.item())
                                if args.store_all_class_attention:
                                    att_vec = A.detach().cpu().numpy().astype('float32')  # (C,N)
                                else:
                                    att_vec = A[pred_cls].detach().cpu().numpy().astype('float32')  # (N,)
                                # coords clean
                                coords_clean = []
                                for c in cors:
                                    if isinstance(c, (list, tuple)) and len(c) == 2:
                                        coords_clean.append((int(c[0]), int(c[1])))
                                    elif isinstance(c, str):
                                        s = c.replace('(', '').replace(')', '').replace(',', ' ').replace('_', ' ')
                                        parts = [p for p in s.split() if p]
                                        if len(parts) == 2:
                                            try:
                                                coords_clean.append((int(float(parts[0])), int(float(parts[1]))))
                                            except:
                                                continue
                                if fold_mem is not None:
                                    if split_name not in fold_mem:
                                        fold_mem[split_name] = {}
                                    fold_mem[split_name][sid] = {
                                        'pred_class': pred_cls,
                                        'true_label': int(label.item()) if hasattr(label, 'item') else int(label[0]),
                                        'attention': att_vec,
                                        'coords': coords_clean,
                                        'mode': 'full' if args.store_all_class_attention else 'pred_only'
                                    }
                    if fold_mem is not None:
                        attention_memory[f'fold_{i}'] = fold_mem
            except Exception as e:
                print(f"[ERROR] attention export failed for fold {i}: {e}")

    final_df = pd.DataFrame({
        'folds': folds,
        'test_auc': all_test_auc,
        'val_auc': all_val_auc,
        'test_acc': all_test_acc,
        'val_acc': all_val_acc,
        'test_iauc': all_test_iauc,
        'val_iauc': all_val_iauc
    })
    # Append mean row for quick reference
    try:
        mean_row = pd.DataFrame([{
            'folds': 'mean',
            'test_auc': np.mean(all_test_auc) if all_test_auc else np.nan,
            'val_auc': np.mean(all_val_auc) if all_val_auc else np.nan,
            'test_acc': np.mean(all_test_acc) if all_test_acc else np.nan,
            'val_acc': np.mean(all_val_acc) if all_val_acc else np.nan,
            'test_iauc': np.mean(all_test_iauc) if all_test_iauc else np.nan,
            'val_iauc': np.mean(all_val_iauc) if all_val_iauc else np.nan
        }])
        final_df = pd.concat([final_df, mean_row], ignore_index=True)
    except Exception as _e:
        print(f"[WARN] Could not append mean row to summary.csv: {_e}")

    if len(folds) != args.k:
        save_name = 'summary_partial_{}_{}.csv'.format(start, end)
    else:
        save_name = 'summary.csv'
    final_df.to_csv(os.path.join(args.results_dir, save_name))
    

    # finalize return object and optional pickle
    if args.collect_attention_in_memory and args.save_attention_pickle and attention_memory:
        import pickle
        pkl_path = os.path.join(args.results_dir, 'all_folds_attention.pkl')
        with open(pkl_path, 'wb') as pf:
            pickle.dump(attention_memory, pf)
        print(f"[INFO] In-memory attention saved to {pkl_path}")

    # ============== Export attention to flat CSV (patch-level) ==============
    # Heatmap 機能を一旦除去し、attention_memory から直接 CSV を出力
    # 条件: in-memory 収集が有効な場合のみ
    if attention_memory:
        csv_dir = os.path.join(args.results_dir, 'attention_csv')
        os.makedirs(csv_dir, exist_ok=True)
        csv_path = os.path.join(csv_dir, 'attention_patch_level.csv')
        with open(csv_path, 'w') as f:
            f.write('fold,split,slide_id,pred_class,true_label,mode,class_idx,patch_idx,x,y,attention\n')
            for fold_key, fold_dict in attention_memory.items():
                for split_name, slides_dict in fold_dict.items():
                    for slide_id, info in slides_dict.items():
                        att = info['attention']
                        coords = info['coords']
                        pred_cls = info['pred_class']
                        true_label = info['true_label']
                        mode = info.get('mode', 'pred_only')
                        if att is None or len(coords) == 0:
                            continue
                        att_np = np.asarray(att)
                        # shape handling
                        if mode == 'full' and att_np.ndim == 2:
                            C, N = att_np.shape
                            # ensure coords length alignment
                            N_use = min(N, len(coords))
                            for c_idx in range(C):
                                row_vec = att_np[c_idx, :N_use]
                                for p_idx in range(N_use):
                                    x, y = coords[p_idx]
                                    f.write(f"{fold_key},{split_name},{slide_id},{pred_cls},{true_label},{mode},{c_idx},{p_idx},{x},{y},{row_vec[p_idx]:.6f}\n")
                        else:
                            # predicted class vector (N,)
                            if att_np.ndim != 1:
                                att_np = att_np.reshape(-1)
                            N_use = min(len(att_np), len(coords))
                            for p_idx in range(N_use):
                                x, y = coords[p_idx]
                                f.write(f"{fold_key},{split_name},{slide_id},{pred_cls},{true_label},{mode},{pred_cls},{p_idx},{x},{y},{att_np[p_idx]:.6f}\n")
        print(f"[INFO] Attention patch-level CSV exported: {csv_path}")

    return {
        'fold_metrics': {
            'folds': folds,
            'test_auc': all_test_auc,
            'val_auc': all_val_auc,
            'test_acc': all_test_acc,
            'val_acc': all_val_acc,
            'test_iauc': all_test_iauc,
            'val_iauc': all_val_iauc
        },
        'attention_memory': attention_memory if args.collect_attention_in_memory else None
    }

# Generic training settings
parser = argparse.ArgumentParser(description='Configurations for WSI Training')
parser.add_argument('--data_root_dir', type=str, default=None, 
                    help='data directory')
parser.add_argument('--max_epochs', type=int, default=200,
                    help='maximum number of epochs to train (default: 200)')
parser.add_argument('--lr', type=float, default=1e-4,
                    help='learning rate (default: 0.0001)')
parser.add_argument('--label_frac', type=float, default=1.0,
                    help='fraction of training labels (default: 1.0)')
parser.add_argument('--reg', type=float, default=1e-5,
                    help='weight decay (default: 1e-5)')
parser.add_argument('--seed', type=int, default=1, 
                    help='random seed for reproducible experiment (default: 1)')
parser.add_argument('--k', type=int, default=10, help='number of folds (default: 10)')
parser.add_argument('--k_start', type=int, default=-1, help='start fold (default: -1, last fold)')
parser.add_argument('--k_end', type=int, default=-1, help='end fold (default: -1, first fold)')
parser.add_argument('--results_dir', default='./results', help='results directory (default: ./results)')
parser.add_argument('--split_dir', type=str, default=None, 
                    help='manually specify the set of splits to use, ' 
                    +'instead of infering from the task and label_frac argument (default: None)')
parser.add_argument('--log_data', action='store_true', default=False, help='log data using tensorboard')
parser.add_argument('--testing', action='store_true', default=False, help='debugging tool')
parser.add_argument('--early_stopping', action='store_true', default=False, help='enable early stopping')
parser.add_argument('--opt', type=str, choices = ['adam', 'sgd'], default='adam')
parser.add_argument('--drop_out', action='store_true', default=False, help='enabel dropout (p=0.25)')
parser.add_argument('--dropout_rate', type=float, default=0.25, help='dropout rate (default: 0.25)')
parser.add_argument('--task', type=str)
parser.add_argument('--model_type', type=str, choices=['wsod', 'wsod_nic','wsod_nic_single','nicwss','clam_sb', 'clam_mb', 'pmil', 'opmil', 'PAMIL'], 
                    default='PAMIL', 
                    help='type of model (default: clam_sb, clam w/ single attention branch)')

parser.add_argument('--exp_code', type=str, help='experiment code for saving results')
parser.add_argument('--weighted_sample', action='store_true', default=False, help='enable weighted sampling')
parser.add_argument('--model_size', type=str, choices=['small', 'big'], default='small', help='size of model, does not affect mil')
parser.add_argument('--fea_dim', type=int, default=1024,
                     help='the original dimensions of patch embedding')
parser.add_argument('--load_checkpoint', action='store_true', default=False, 
                    help='if load the model checkpoint')
parser.add_argument('--bag_loss', type=str, choices=['svm', 'ce', 'bce'], default='ce',
                     help='slide-level classification loss function (default: ce)')

# Which metric to use to select the checkpoint for final evaluation
parser.add_argument('--selection_metric', type=str, choices=['val_auc', 'val_loss', 'final'], default='val_auc',
                    help='Metric for selecting checkpoint at evaluation time: val_auc, val_loss, or final')

### proto attention specific 
parser.add_argument('--num_protos', type=int, default=8, help='the number of protos')
parser.add_argument('--proto_path', type=str, default='./datasets_proto', help='path to pre-clustering prototype')
parser.add_argument('--proto_pred', action='store_true', default=False, help='whether use proto to pred the logits')
parser.add_argument('--proto_weight', type=float, default=0.5, help='the weight of the prototype loss and normal loss')
parser.add_argument('--w_er', type=float, default=0.4, help='the weight of the er loss function (paper: λer=0.4)')
parser.add_argument('--w_clst', type=float, default=-0.2, 
                    help='the weight of the clst loss function (paper: λclst=-0.2), must be negative')
parser.add_argument('--w_inst', type=float, default=0.5, 
                    help='the weight of the inst loss function')
parser.add_argument('--w_att_er', type=float, default=0.2, 
                    help='the weight of the er loss for attention score')
parser.add_argument('--save_proto', action='store_true', default=False,
                    help='if save the prototype')
parser.add_argument('--inst_pred', action='store_true', default=False, 
                    help='if use the instance loss')
parser.add_argument('--attention_er', action='store_true', default=False, 
                    help='if use the attention similarity loss')
parser.add_argument('--k_sample', type=int, default=8, help='the number to sample')
parser.add_argument('--w_proto_clst', type=float, default=-0.2, 
                    help='the weight of the clst loss to proto -> patch, must be negative')

### Multi-Head Attention specific
parser.add_argument('--use_multihead', action='store_true', default=False,
                    help='Use Multi-Head Attention instead of single-head attention')
parser.add_argument('--n_heads', type=int, default=128,
                    help='Number of attention heads for Multi-Head Attention (default changed to 128)')
parser.add_argument('--learnable_temperatures', action='store_true', default=False,
                    help='If set, treat per-head temperatures as learnable parameters instead of fixed buffers')
parser.add_argument('--topk', type=int, default=None,
                    help='Top-k pooling: use only top-k patches per class for aggregation (None = standard softmax)')
parser.add_argument('--head_specialization', type=str, 
                    choices=['global', 'local', 'mixed', 'custom', 'pathology', 'spatial', 'diagnostic'], 
                    default=None,
                    help='Head specialization strategy: pathology (nuclear/cytoplasm/boundary/tissue), spatial (fine/neighbor/medium/global), diagnostic (abnormal/chromatin/density/background)')
parser.add_argument('--head_temperatures', nargs='+', type=float, default=None,
                    help='Temperature per head (controls attention sharpness). Example: --head_temperatures 1.0 0.5 2.0 1.5')
parser.add_argument('--temperature_scheme', type=str, choices=['single','lin','exp','group','block'], default=None,
                    help='Auto-generate per-head temperature list when head_temperatures is not provided.')
parser.add_argument('--temp_single', type=float, default=1.0, help='Temperature used for all heads when scheme=single')
parser.add_argument('--temp_lin_start', type=float, default=0.5, help='Linear start temperature when scheme=lin')
parser.add_argument('--temp_lin_end', type=float, default=2.0, help='Linear end temperature when scheme=lin')
parser.add_argument('--temp_exp_base', type=float, default=1.05, help='Exponential base (>1 softens later heads) when scheme=exp')
parser.add_argument('--temp_group_values', nargs='+', type=float, default=None,
                    help='Values cycled head-by-head when scheme=group (e.g. 0.6 0.8 1.0 1.2 1.4)')
parser.add_argument('--temp_block_values', nargs='+', type=float, default=None,
                    help='Values applied block-wise when scheme=block (each value repeated equally).')
parser.add_argument('--cross_bidirectional', action='store_true', default=False,
                    help='Enable bidirectional cross-attention (prototypes↔patches) when using Multi-Head Attention')
parser.add_argument('--cross_merge', type=str, choices=['avg', 'sum', 'concat'], default='avg',
                    help="Merge strategy for bidirectional cross-attention: avg, sum, or concat (with projection)")

### Attention Visualization specific
parser.add_argument('--patch_size', type=int, default=512,
                    help='patch size (used when saving NPZ)')
parser.add_argument('--save_attention', action='store_true', default=False,
                    help='Save attention NPZ per split (pred-class vector & all-class matrix)')
parser.add_argument('--attention_out_dir', type=str, default='attention_npz',
                    help='Directory (under results_dir) to save NPZ attention files')
parser.add_argument('--collect_attention_in_memory', action='store_true', default=False,
                    help='Collect patch-level attention vectors in memory per specified splits')
parser.add_argument('--store_all_class_attention', action='store_true', default=False,
                    help='Store full (C x N) attention matrix instead of only predicted-class vector when collecting in memory')
parser.add_argument('--save_attention_pickle', action='store_true', default=False,
                    help='If collecting in memory, also serialize all folds attention to a pickle file')
parser.add_argument('--save_attention_splits', type=str, default='test',
                    help="Comma-separated splits to export attention for (train,val,test,all). Default: test")

### Validation/Test repartition (optional)
parser.add_argument('--repartition_val_to_test', action='store_true', default=False,
                    help='Move a portion of validation set into test set (applied per fold, stratified)')
parser.add_argument('--val_to_test_ratio', type=float, default=0.5,
                    help='Ratio of validation samples to move to test (default: 0.5). Applied per class.')

### Prototype push control (optional)
parser.add_argument('--disable_push', action='store_true', default=False,
                    help='Disable prototype push phase during training')

### Prototype push timing overrides (optional)
parser.add_argument('--push_start', type=int, default=None,
                    help='Override prototype push_start (default: from utils.train_utils.Settings). If set and --push_epochs is not set, push_epochs becomes [push_start].')
parser.add_argument('--push_epochs', nargs='+', type=int, default=None,
                    help='Override prototype push_epochs as a space-separated list of epochs (e.g., --push_epochs 20 40). If set, push_start becomes min(push_epochs).')

### Class balancing arguments
parser.add_argument('--balance_classes', action='store_true', default=False,
                    help='Enable class balancing to achieve specified sample counts or ratios')
parser.add_argument('--target_ratio_0', type=float, default=0.5,
                    help='Target ratio for class 0 (default: 0.5 for 1:1 balanced)')
parser.add_argument('--target_ratio_1', type=float, default=0.5,  
                    help='Target ratio for class 1 (default: 0.5 for 1:1 balanced)')
parser.add_argument('--target_samples_0', type=int, default=None,
                    help='Fixed number of samples for class 0 (overrides ratio if specified)')
parser.add_argument('--target_samples_1', type=int, default=None,
                    help='Fixed number of samples for class 1 (overrides ratio if specified)')
parser.add_argument('--target_samples_2', type=int, default=None,
                    help='Fixed number of samples for class 2 (overrides ratio if specified)')
parser.add_argument('--target_samples_3', type=int, default=None,
                    help='Fixed number of samples for class 3 (overrides ratio if specified)')

### Label-based class balancing arguments (more intuitive)
parser.add_argument('--target_samples_nilm', type=int, default=None,
                    help='Fixed number of samples for NILM class (cervical dataset)')
parser.add_argument('--target_samples_hsil', type=int, default=None,
                    help='Fixed number of samples for HSIL class (cervical dataset)')
parser.add_argument('--target_samples_lsil', type=int, default=None,
                    help='Fixed number of samples for LSIL class (cervical dataset)')
parser.add_argument('--target_samples_scc', type=int, default=None,
                    help='Fixed number of samples for SCC class (cervical dataset)')
parser.add_argument('--target_samples_abnormal', type=int, default=None,
                    help='Fixed number of samples for abnormal class (cervical_nilm_binary)')
parser.add_argument('--target_samples_normal', type=int, default=None,
                    help='Fixed number of samples for normal class (cervical_nilm_binary)')

args = parser.parse_args()
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Optional: override prototype push schedule (configs lives in utils.core_utils) ---
try:
    import utils.core_utils as _core_utils
    if args.push_epochs is not None and len(args.push_epochs) > 0:
        _core_utils.configs.push_epochs = [int(e) for e in args.push_epochs]
        _core_utils.configs.push_start = int(min(_core_utils.configs.push_epochs))
        print(f"[INFO] Override push schedule: push_start={_core_utils.configs.push_start}, push_epochs={_core_utils.configs.push_epochs}")
    elif args.push_start is not None:
        _core_utils.configs.push_start = int(args.push_start)
        # If a schedule exists, align it to push_start unless user provided explicit epochs.
        _core_utils.configs.push_epochs = [int(args.push_start)]
        print(f"[INFO] Override push schedule: push_start={_core_utils.configs.push_start}, push_epochs={_core_utils.configs.push_epochs}")
except Exception as _e:
    print(f"[WARN] Could not apply push_start/push_epochs overrides: {_e}")

# --- Automatic temperature generation (only if multi-head & no explicit list provided) ---
if getattr(args, 'use_multihead', False) and args.head_temperatures is None and args.temperature_scheme:
    n = args.n_heads
    temps = []
    scheme = args.temperature_scheme
    try:
        if scheme == 'single':
            temps = [args.temp_single] * n
        elif scheme == 'lin':
            import numpy as _np
            temps = list(_np.linspace(args.temp_lin_start, args.temp_lin_end, n))
        elif scheme == 'exp':
            # Center around ~1.0 by scaling base**(i/(n-1)) then normalize median to 1
            base = args.temp_exp_base
            raw = [base ** (i/(n-1)) for i in range(n)]
            # normalize so middle head ~1.0
            mid = raw[n//2]
            temps = [v / mid for v in raw]
        elif scheme == 'group':
            vals = args.temp_group_values or [0.6,0.8,1.0,1.2,1.4]
            for i in range(n):
                temps.append(vals[i % len(vals)])
        elif scheme == 'block':
            vals = args.temp_block_values or [0.6,0.9,1.2,1.5]
            block = max(1, n // len(vals))
            for v in vals:
                temps.extend([v]*block)
            # pad or trim
            if len(temps) < n:
                temps.extend([vals[-1]]*(n-len(temps)))
            temps = temps[:n]
        else:
            print(f"[WARN] Unknown temperature_scheme {scheme}; skipping auto-generation")
            temps = None
    except Exception as _e:
        print(f"[WARN] Failed to build temperatures for scheme={scheme}: {_e}")
        temps = None
    if temps is not None:
        args.head_temperatures = temps
        print(f"[INFO] Generated {scheme} temperature list (n={n}): {temps[:8]}{' ...' if len(temps)>8 else ''}")

def seed_torch(seed=7):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

seed_torch(args.seed)

encoding_size = 1024
settings = {'num_splits': args.k, 
            'k_start': args.k_start,
            'k_end': args.k_end,
            'task': args.task,
            'max_epochs': args.max_epochs, 
            'results_dir': args.results_dir, 
            'experiment': args.exp_code,
            'reg': args.reg,
            'label_frac': args.label_frac,
            'seed': args.seed,
            'model_type': args.model_type,
            'model_size': args.model_size,
            "use_drop_out": args.drop_out,
            'weighted_sample': args.weighted_sample,
            'fea_dim': args.fea_dim,
            'opt': args.opt,
            'num_protos': args.num_protos,
            'proto_path': args.proto_path,
            'proto_pred': args.proto_pred,
            "proto_weight": args.proto_weight,
            'w_er': args.w_er,
            'w_clst': args.w_clst,
            'w_inst': args.w_inst,
            'w_att_er': args.w_att_er,
            'w_proto_clst': args.w_proto_clst,
            'disable_push': getattr(args, 'disable_push', False),
            'push_start': getattr(args, 'push_start', None),
            'push_epochs': getattr(args, 'push_epochs', None)}

print('\nLoad Dataset')

if args.task == 'renal_subtype_yfy':
    args.n_classes=3
    if args.model_type in ['PAMIL']:
        dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/renal_subtyping_yfy_npy.csv',
                            data_dir = os.path.join(args.data_root_dir),
                            data_mag = '0_1024',
                            shuffle = False, 
                            seed = 10, 
                            print_info = True,
                            label_dict = {'ccrcc':0, 'prcc':1, 'chrcc':2},
                            patient_strat= False,
                            ignore=[])
elif args.task == 'renal_subtype':
    args.n_classes=3
    if args.model_type in ['PAMIL']:
        dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/renal_subtyping_npy.csv',
                            data_dir = os.path.join(args.data_root_dir),
                            data_mag = '1_512',
                            shuffle = False, 
                            seed = 10, 
                            print_info = True,
                            label_dict = {'ccrcc':0, 'prcc':1, 'chrcc':2},
                            patient_strat= False,
                            ignore=[])
            
elif args.task == 'lung_subtype':
    args.n_classes=2
    if args.model_type in ['PAMIL']:
        dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/lung_subtyping_npy.csv',
                            data_dir = os.path.join(args.data_root_dir),
                            data_mag = '1_512',
                            shuffle = False, 
                            seed = 10, 
                            print_info = True,
                            label_dict = {'luad':0, 'lusc':1},
                            patient_strat= False,
                            ignore=[])
elif args.task == 'cervical_subtype':
    args.n_classes=4  # 4クラス分類に変更
    if args.model_type in ['PAMIL']:
        # Set up target samples or ratio for 4-class balancing if balance_classes is enabled
        target_ratio = None
        target_samples = None
        
        if args.balance_classes:
            # Check label-based arguments first (more intuitive)
            if any([args.target_samples_nilm is not None, args.target_samples_hsil is not None, 
                   args.target_samples_lsil is not None, args.target_samples_scc is not None]):
                target_samples = {}
                if args.target_samples_nilm is not None:
                    target_samples[0] = args.target_samples_nilm  # NILM -> class 0
                    print(f"Using fixed sample count for NILM: {args.target_samples_nilm}")
                if args.target_samples_hsil is not None:
                    target_samples[1] = args.target_samples_hsil  # HSIL -> class 1
                    print(f"Using fixed sample count for HSIL: {args.target_samples_hsil}")
                if args.target_samples_lsil is not None:
                    target_samples[2] = args.target_samples_lsil  # LSIL -> class 2
                    print(f"Using fixed sample count for LSIL: {args.target_samples_lsil}")
                if args.target_samples_scc is not None:
                    target_samples[3] = args.target_samples_scc  # SCC -> class 3
                    print(f"Using fixed sample count for SCC: {args.target_samples_scc}")
            # Fallback to class number-based arguments
            elif any([args.target_samples_0 is not None, args.target_samples_1 is not None, 
                     args.target_samples_2 is not None, args.target_samples_3 is not None]):
                target_samples = {}
                if args.target_samples_0 is not None:
                    target_samples[0] = args.target_samples_0
                    print(f"Using fixed sample count for class 0 (NILM): {args.target_samples_0}")
                if args.target_samples_1 is not None:
                    target_samples[1] = args.target_samples_1
                    print(f"Using fixed sample count for class 1 (HSIL): {args.target_samples_1}")
                if args.target_samples_2 is not None:
                    target_samples[2] = args.target_samples_2
                    print(f"Using fixed sample count for class 2 (LSIL): {args.target_samples_2}")
                if args.target_samples_3 is not None:
                    target_samples[3] = args.target_samples_3
                    print(f"Using fixed sample count for class 3 (SCC): {args.target_samples_3}")
            else:
                # Use equal distribution for 4 classes
                target_ratio = {0: 1/4, 1: 1/4, 2: 1/4, 3: 1/4}
                print(f"Using class balancing with equal distribution: {target_ratio}")
                
        dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/cervical_subtyping_npy.csv',
                            data_dir = os.path.join(args.data_root_dir),
                            data_mag = '1_512',
                            shuffle = False, 
                            seed = 10, 
                            print_info = True,
                            label_dict = {0:0, 1:1, 2:2, 3:3},  # 4クラス対応
                            patient_strat= False,
                            ignore=[],
                            balance_classes = args.balance_classes,
                            target_ratio = target_ratio,
                            target_samples = target_samples)
elif args.task == 'cervical_nilm_binary':
    args.n_classes = 2
    if args.model_type in ['PAMIL']:
        # Set up target samples or ratio for 1:1 balancing if balance_classes is enabled
        target_ratio = None
        target_samples = None
        
        if args.balance_classes:
            # Check label-based arguments first (more intuitive)
            if any([args.target_samples_normal is not None, args.target_samples_abnormal is not None]):
                target_samples = {}
                if args.target_samples_normal is not None:
                    target_samples[0] = args.target_samples_normal  # Normal (NILM) -> class 0
                    print(f"Using fixed sample count for Normal/NILM: {args.target_samples_normal}")
                if args.target_samples_abnormal is not None:
                    target_samples[1] = args.target_samples_abnormal  # Abnormal (HSIL+LSIL) -> class 1
                    print(f"Using fixed sample count for Abnormal (HSIL+LSIL): {args.target_samples_abnormal}")
            # Fallback to class number-based arguments
            elif any([args.target_samples_0 is not None, args.target_samples_1 is not None, 
                     args.target_samples_2 is not None, args.target_samples_3 is not None]):
                target_samples = {}
                if args.target_samples_0 is not None:
                    target_samples[0] = args.target_samples_0
                    print(f"Using fixed sample count for class 0 (NILM): {args.target_samples_0}")
                
                # 異常クラス（1,2,3）の合計を計算
                abnormal_total = 0
                abnormal_parts = []
                if args.target_samples_1 is not None:
                    abnormal_total += args.target_samples_1
                    abnormal_parts.append(f"HSIL:{args.target_samples_1}")
                if args.target_samples_2 is not None:
                    abnormal_total += args.target_samples_2
                    abnormal_parts.append(f"LSIL:{args.target_samples_2}")
                if args.target_samples_3 is not None:
                    abnormal_total += args.target_samples_3
                    abnormal_parts.append(f"SCC:{args.target_samples_3}")
                
                if abnormal_total > 0:
                    target_samples[1] = abnormal_total
                    print(f"Using fixed sample count for class 1 (異常あり): {abnormal_total} ({' + '.join(abnormal_parts)})")
            else:
                # Use ratio-based balancing
                target_ratio = {0: args.target_ratio_0, 1: args.target_ratio_1}
                if args.target_ratio_0 + args.target_ratio_1 != 1.0:
                    print(f"Warning: Target ratios sum to {args.target_ratio_0 + args.target_ratio_1}, adjusting to sum to 1.0")
                    total_ratio = args.target_ratio_0 + args.target_ratio_1
                    target_ratio = {0: args.target_ratio_0/total_ratio, 1: args.target_ratio_1/total_ratio}
                print(f"Using class balancing with target ratio: {target_ratio}")
        
        dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/cervical_subtyping_npy.csv',
                            data_dir = os.path.join(args.data_root_dir),
                            data_mag = '1_512',
                            shuffle = False,
                            seed = 10,
                            print_info = True,
                            label_dict = {0:0, 1:1, 2:1, 3:1},  # 0=NILM, 1/2/3=非NILM
                            patient_strat = False,
                            ignore=[],
                            balance_classes = args.balance_classes,
                            target_ratio = target_ratio,
                            target_samples = target_samples)
elif args.task == 'cervical_nilm_100':
    args.n_classes = 2  # Binary: NILM vs 非NILM
    if args.model_type in ['PAMIL']:
        target_ratio = None
        target_samples = None
        if args.balance_classes:
            # Label-based arguments (intuitive naming)
            if args.target_samples_normal is not None or args.target_samples_abnormal is not None:
                target_samples = {}
                if args.target_samples_normal is not None:
                    target_samples[0] = args.target_samples_normal  # NILM (Normal)
                    print(f"Using fixed sample count for Normal (NILM): {args.target_samples_normal}")
                if args.target_samples_abnormal is not None:
                    target_samples[1] = args.target_samples_abnormal  # 非NILM (Abnormal)
                    print(f"Using fixed sample count for Abnormal (non-NILM): {args.target_samples_abnormal}")
            # Fallback to numeric class arguments
            elif args.target_samples_0 is not None or args.target_samples_1 is not None:
                target_samples = {}
                if args.target_samples_0 is not None:
                    target_samples[0] = args.target_samples_0
                    print(f"Using fixed sample count for class 0 (NILM): {args.target_samples_0}")
                if args.target_samples_1 is not None:
                    target_samples[1] = args.target_samples_1
                    print(f"Using fixed sample count for class 1 (non-NILM): {args.target_samples_1}")
            else:
                # Ratio-based balancing
                target_ratio = {0: args.target_ratio_0, 1: args.target_ratio_1}
                if abs((args.target_ratio_0 + args.target_ratio_1) - 1.0) > 1e-6:
                    total_ratio = args.target_ratio_0 + args.target_ratio_1
                    target_ratio = {0: args.target_ratio_0/total_ratio, 1: args.target_ratio_1/total_ratio}
                print(f"Using class balancing with target ratio: {target_ratio}")
        dataset = Generic_MIL_Dataset(
            csv_path='dataset_csv/cervical_subtyping_npy.csv',
            data_dir=os.path.join(args.data_root_dir),
            data_mag='1_512',
            shuffle=False,
            seed=10,
            print_info=True,
            label_dict={0:0, 1:1, 2:1, 3:1},  # 0=NILM, others=abnormal
            patient_strat=False,
            ignore=[],
            balance_classes=args.balance_classes,
            target_ratio=target_ratio,
            target_samples=target_samples
        )
else:
    raise NotImplementedError
        
if not os.path.isdir(args.results_dir):
    os.mkdir(args.results_dir)

args.results_dir = os.path.join(args.results_dir, str(args.exp_code) + '_s{}'.format(args.seed))
if not os.path.isdir(args.results_dir):
    os.mkdir(args.results_dir)

if args.split_dir is None:
    args.split_dir = os.path.join('splits', args.task+'_{}'.format(int(args.label_frac*100)))
else:
    args.split_dir = os.path.join('splits', args.split_dir)


print('split_dir: ', args.split_dir)
os.makedirs(args.split_dir, exist_ok=True)
assert os.path.isdir(args.split_dir)

settings.update({'split_dir': args.split_dir})


with open(args.results_dir + '/experiment_{}.txt'.format(args.exp_code), 'w') as f:
    print(settings, file=f)
f.close()


print("################# Settings ###################")
for key, val in settings.items():
    print("{}:  {}".format(key, val))        

if __name__ == "__main__":
    results = main(args)
    print("finished!")
    print("end script")


