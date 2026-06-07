import numpy as np
import torch
from utils.utils import *
from utils.train_utils import *
from utils.visualization import create_visualizer_for_task
import os
import json
import torch.nn as nn
from datasets.dataset_generic import save_splits
from datasets.dataset_generic_npy import get_split_loader
from models.model_protoattention import PAMIL as PAMIL_Original, push as push_original
from models.model_multihead_attention import PAMIL_MultiHead, push as push_multihead
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, classification_report
from sklearn.metrics import auc as calc_auc
import torch.nn.functional as F

# torch.multiprocessing.set_start_method('spawn', force=True)

configs = get_settings()

class Accuracy_Logger(object):
    """Accuracy logger"""
    def __init__(self, n_classes):
        super(Accuracy_Logger, self).__init__()
        self.n_classes = n_classes
        self.initialize()

    def initialize(self):
        self.data = [{"count": 0, "correct": 0} for i in range(self.n_classes)]
    
    def log(self, Y_hat, Y):
        Y_hat = int(Y_hat)
        Y = int(Y)
        self.data[Y]["count"] += 1
        self.data[Y]["correct"] += (Y_hat == Y)
    
    def log_batch(self, Y_hat, Y):
        Y_hat = np.array(Y_hat).astype(int)
        Y = np.array(Y).astype(int)
        for label_class in np.unique(Y):
            cls_mask = Y == label_class
            self.data[label_class]["count"] += cls_mask.sum()
            self.data[label_class]["correct"] += (Y_hat[cls_mask] == Y[cls_mask]).sum()
    
    def get_summary(self, c):
        count = self.data[c]["count"] 
        correct = self.data[c]["correct"]
        
        if count == 0: 
            acc = None
        else:
            acc = float(correct) / count
        
        return acc, correct, count
    
class EarlyStopping:
    """Early stops the training if validation AUC doesn't improve after a given patience."""
    def __init__(self, patience=20, stop_epoch=35, verbose=False):
        self.patience = patience
        self.stop_epoch = stop_epoch
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_auc_max = -np.inf

    def __call__(self, epoch, val_auc, model, ckpt_name='checkpoint.pt'):
        score = val_auc

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_auc, model, ckpt_name)
        elif score < self.best_score:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience and epoch > self.stop_epoch:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_auc, model, ckpt_name)
            self.counter = 0
        return self.early_stop

    def save_checkpoint(self, val_auc, model, ckpt_name):
        if self.verbose:
            print(f'Validation AUC increased ({self.val_auc_max:.6f} --> {val_auc:.6f}).  Saving model ...')
        torch.save(model.state_dict(), ckpt_name)
        self.val_auc_max = val_auc

    def reset(self):
        """Reset counter and best score after proto push."""
        self.counter = 0
        self.best_score = None


def train(datasets, cur, args):
    """   
        train for a single fold
    """
    print('\nTraining Fold {}!'.format(cur))
    writer_dir = os.path.join(args.results_dir, str(cur))
    if not os.path.isdir(writer_dir):
        os.mkdir(writer_dir)

    # Initialize visualizer (per-fold directory to avoid overwrite)
    fold_results_dir = os.path.join(args.results_dir, str(cur))
    os.makedirs(fold_results_dir, exist_ok=True)
    visualizer = create_visualizer_for_task(args.task, fold_results_dir, args.n_classes)
    # annotate push timing on plots if available
    try:
        push_events = []
        if hasattr(configs, 'push_epochs') and isinstance(getattr(configs, 'push_epochs'), (list, tuple)) and len(configs.push_epochs) > 0:
            push_events = list(configs.push_epochs)
        elif hasattr(configs, 'push_start'):
            push_events = [int(getattr(configs, 'push_start'))]
        if hasattr(visualizer, 'set_push_epochs') and push_events:
            visualizer.set_push_epochs(push_events)
    except Exception as _e:
        print(f"[WARN] Could not set push markers on visualizer: {_e}")
    
    if args.log_data:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter(writer_dir, flush_secs=15)

    else:
        writer = None
        
    print('\nInit loss function...', end=' ')
    if args.bag_loss == 'svm':
        from topk.svm import SmoothTop1SVM
        loss_fn = SmoothTop1SVM(n_classes = args.n_classes)
        if device.type == 'cuda':
            loss_fn = loss_fn.cuda()
    elif args.bag_loss == 'bce':
        loss_fn = nn.functional.binary_cross_entropy
    else:
        loss_fn = nn.CrossEntropyLoss()
    print('Done!')
    
    print('\nInit train/val/test splits...', end=' ')
    train_split, val_split, test_split = datasets
    save_splits(datasets, ['train', 'val', 'test'], os.path.join(args.results_dir, 'splits_{}.csv'.format(cur)))
    print('Done!')
    print("Training on {} samples".format(len(train_split)))
    print("Validating on {} samples".format(len(val_split)))
    print("Testing on {} samples".format(len(test_split)))
    
    print('\nInit Model...', end=' ')
    model_dict = {"dropout": args.drop_out, 'n_classes': args.n_classes}
    
    # Add dropout rate if dropout is enabled
    if args.drop_out and hasattr(args, 'dropout_rate'):
        model_dict.update({"dropout_rate": args.dropout_rate})
    
    if args.model_size is not None and args.model_type != 'mil':
        model_dict.update({"size_arg": args.model_size})
    

    if args.model_type in ['PAMIL']:
        model_dict.update({'n_protos': args.num_protos})
        model_dict.update({'proto_path': os.path.join(args.proto_path, f'{args.task}_{args.num_protos}_{cur}', f'train_instance_feats_proto.npy')})
        model_dict.update({'proto_pred': args.proto_pred})
        model_dict.update({'proto_weight': args.proto_weight})
        model_dict.update({'inst_pred': args.inst_pred})
        model_dict.update({'k_sample': args.k_sample})
        # Pass detected feature dim to model constructors (L) so model input size matches extractor
        if hasattr(args, 'fea_dim') and args.fea_dim is not None:
            model_dict.update({'L': int(args.fea_dim)})
        
        # Multi-Head Attention support
        if hasattr(args, 'use_multihead') and args.use_multihead:
            model_dict.update({'n_heads': args.n_heads})
            
            # Head specialization設定
            if hasattr(args, 'head_specialization') and args.head_specialization:
                model_dict.update({'head_specialization': args.head_specialization})
                print(f"Using head specialization: {args.head_specialization}")
            
            # Head毎の温度設定
            if hasattr(args, 'head_temperatures') and args.head_temperatures:
                if len(args.head_temperatures) == args.n_heads:
                    model_dict.update({'temperature_per_head': args.head_temperatures})
                    print(f"Using custom head temperatures: {args.head_temperatures}")
                else:
                    print(f"Warning: head_temperatures length ({len(args.head_temperatures)}) != n_heads ({args.n_heads}). Using default temperatures.")

            # 温度パラメータを学習させるかどうか
            if hasattr(args, 'learnable_temperatures'):
                model_dict.update({'learnable_temperature': args.learnable_temperatures})
            
            # Cross-attention options
            if hasattr(args, 'cross_bidirectional'):
                model_dict.update({'cross_bidirectional': args.cross_bidirectional})
                if args.cross_bidirectional:
                    print(f"Enable bidirectional cross-attention: {args.cross_bidirectional}")
            if hasattr(args, 'cross_merge') and args.cross_merge:
                model_dict.update({'cross_merge': args.cross_merge})
                print(f"Cross-attention merge strategy: {args.cross_merge}")

            if hasattr(args, 'topk') and args.topk is not None:
                model_dict.update({'topk': args.topk})
                print(f"Using Top-k pooling: k={args.topk}")
            model = PAMIL_MultiHead(**model_dict)
            print(f"Using Multi-Head PAMIL with {args.n_heads} heads")
        else:
            model = PAMIL_Original(**model_dict)
            print("Using original single-head PAMIL")
        
    model.to(device)
    print('Done!')
    print_network(model)

    print('\nInit optimizer ...', end=' ')
    optimizer = get_optim(model, args)
    print('Done!')
    
    # Helpers to adjust optimizer LR during cooldown after push
    def _get_current_lrs(opt):
        return [g.get('lr', 0.0) for g in opt.param_groups]
    def _set_lrs(opt, lrs):
        for g, lr in zip(opt.param_groups, lrs):
            g['lr'] = lr
    def _scale_lrs(opt, scale):
        for g in opt.param_groups:
            g['lr'] = g.get('lr', 0.0) * scale
    
    last_mode_iters_target = configs.num_last_layer_iterations
    cooldown_lrs_backup = None
    cooldown_scaled = False
    # resolve fold-specific cooldown overrides
    eff_cooldown_scale = getattr(configs, 'post_push_lr_scale', 0.5)
    eff_cooldown_iters = int(getattr(configs, 'post_push_last_iters', max(1, configs.num_last_layer_iterations)))
    eff_postpush_patience = int(getattr(configs, 'post_push_patience', 10))
    try:
        fold_overrides = getattr(configs, 'fold_overrides', {}) or {}
        if isinstance(fold_overrides, dict) and cur in fold_overrides:
            ov = fold_overrides[cur]
            eff_cooldown_scale = float(ov.get('post_push_lr_scale', eff_cooldown_scale))
            eff_cooldown_iters = int(ov.get('post_push_last_iters', eff_cooldown_iters))
            print(f"[INFO] Using fold-specific cooldown for fold {cur}: LR x{eff_cooldown_scale}, LAST iters={eff_cooldown_iters}")
    except Exception as _e:
        print(f"[WARN] Fold override parse failed: {_e}")
    
    print('\nInit Loaders...', end=' ')
    train_loader = get_split_loader(train_split, training=True, testing = args.testing, weighted = args.weighted_sample)
    val_loader = get_split_loader(val_split,  testing = args.testing)
    test_loader = get_split_loader(test_split, testing = args.testing)
    print('Done!')

    print('\nSetup EarlyStopping...', end=' ')
    if args.early_stopping:
        early_stopping = EarlyStopping(patience=30, stop_epoch=55, verbose=True)

    else:
        early_stopping = None
    print('Done!')

    if args.model_type in ['PAMIL']:
        # init the mode for training
        # mode = TrainMode.WARM
        # for epoch in range(args.max_epochs):
        #     if mode == TrainMode.WARM:
        #         warm_only(model)
        #         if epoch >= 40:
        #             mode = TrainMode.JOINT
        #     elif mode == TrainMode.JOINT:
        #         joint(model)
        #     train_loop_pamil(epoch, model, train_loader, optimizer, args.n_classes, args, writer, loss_fn)
        #     stop = validate_pamil(cur, epoch, model, val_loader, args.n_classes, args,
        #         early_stopping, writer, loss_fn, args.results_dir)
        #     if stop: 
        #         break
        # init the mode
        mode = TrainMode.WARM
        epoch = 0
        iteration = 0
        warm_only(model)
        # Track validation improvement to gate push timing
        best_val_loss = float('inf')
        best_val_auc = -float('inf')
        best_val_nilm_recall = -float('inf')
        last_improve_epoch = -1
        improve_eps = 1e-6
        min_no_improve = int(getattr(configs, 'min_no_improve_for_push', 0))

        def _maybe_save_best_auc_checkpoint(val_auc, epoch):
            nonlocal best_val_auc
            if not np.isfinite(val_auc):
                return
            if val_auc > best_val_auc + improve_eps:
                best_val_auc = val_auc
                best_auc_ckpt_path = os.path.join(args.results_dir, f"s_{cur}_best_auc_checkpoint.pt")
                try:
                    torch.save(model.state_dict(), best_auc_ckpt_path)
                    print(f"[INFO] Saved best-val-AUC checkpoint at epoch {epoch}: {best_auc_ckpt_path} (val_auc={val_auc:.4f})")
                except Exception as _e:
                    print(f"[WARN] Could not save best-val-AUC checkpoint: {_e}")

        def _maybe_save_best_nilm_recall_checkpoint(nilm_recall, epoch):
            nonlocal best_val_nilm_recall
            if not np.isfinite(nilm_recall):
                return
            if nilm_recall > best_val_nilm_recall + improve_eps:
                best_val_nilm_recall = nilm_recall
                ckpt_path = os.path.join(args.results_dir, f"s_{cur}_best_nilm_recall_checkpoint.pt")
                try:
                    torch.save(model.state_dict(), ckpt_path)
                    print(f"[INFO] Saved best-NILM-recall checkpoint at epoch {epoch}: nilm_recall={nilm_recall:.4f}")
                except Exception as _e:
                    print(f"[WARN] Could not save best-NILM-recall checkpoint: {_e}")

        while True:
            if mode == TrainMode.WARM:
                train_loss, train_error, train_auc = train_loop_pamil(epoch, model, train_loader, optimizer, args.n_classes, args, writer, loss_fn)
                stop, val_loss, val_error, val_auc, val_nilm_recall = validate_pamil(cur, epoch, model, val_loader, args.n_classes, args,
                    early_stopping, writer, loss_fn, args.results_dir)
                # [ADDED] EarlyStopping: hard-stop training immediately when flag is True
                if stop:
                    break

                # Update visualization
                visualizer.update_training_history(epoch, train_loss, val_loss, train_error, val_error, train_auc, val_auc)
                _maybe_save_best_auc_checkpoint(val_auc, epoch)
                _maybe_save_best_nilm_recall_checkpoint(val_nilm_recall, epoch)
                # Track best validation
                if val_loss + improve_eps < best_val_loss:
                    best_val_loss = val_loss
                    last_improve_epoch = epoch

                epoch += 1
                if epoch >= configs.num_warm_epochs:
                    mode = TrainMode.JOINT
                    joint(model)
            elif mode == TrainMode.JOINT:
                train_loss, train_error, train_auc = train_loop_pamil(epoch, model, train_loader, optimizer, args.n_classes, args, writer, loss_fn)
                stop, val_loss, val_error, val_auc, val_nilm_recall = validate_pamil(cur, epoch, model, val_loader, args.n_classes, args,
                    early_stopping, writer, loss_fn, args.results_dir)
                # [ADDED] EarlyStopping: hard-stop training immediately when flag is True
                if stop:
                    break

                # Update visualization
                visualizer.update_training_history(epoch, train_loss, val_loss, train_error, val_error, train_auc, val_auc)
                _maybe_save_best_auc_checkpoint(val_auc, epoch)
                _maybe_save_best_nilm_recall_checkpoint(val_nilm_recall, epoch)
                # Track best validation
                if val_loss + improve_eps < best_val_loss:
                    best_val_loss = val_loss
                    last_improve_epoch = epoch
                
                epoch += 1
                # Trigger push only if enabled and schedule matches
                push_disabled = getattr(args, 'disable_push', False)
                has_schedule = hasattr(configs, 'push_epochs') and isinstance(getattr(configs, 'push_epochs'), (list, tuple))
                no_improve_enough = (min_no_improve <= 0) or (last_improve_epoch >= 0 and (epoch - last_improve_epoch) >= min_no_improve)
                # persist across loop: track whether we already rolled back once to avoid re-push
                if 'disable_future_push' not in locals():
                    disable_future_push = False
                should_push_now = (epoch >= configs.push_start) and (not has_schedule or (has_schedule and epoch in configs.push_epochs)) and no_improve_enough and (not disable_future_push)
                if (not push_disabled) and should_push_now:
                    # save checkpoint and baseline before push for potential rollback
                    prepush_ckpt_path = os.path.join(args.results_dir, f"s_{cur}_prepush.pt")
                    try:
                        torch.save(model.state_dict(), prepush_ckpt_path)
                    except Exception as _e:
                        print(f"[WARN] Could not save pre-push checkpoint: {_e}")
                    prepush_best = best_val_loss
                    mode = TrainMode.PUSH
            elif mode == TrainMode.PUSH:
                # Multi-Head Attention support for push
                if hasattr(args, 'use_multihead') and args.use_multihead:
                    push_multihead(train_loader, model, epoch, save_proto = args.save_proto, 
                                 result_dir=args.results_dir, cur=cur)
                else:
                    push_original(train_loader, model, epoch, save_proto = args.save_proto, 
                                result_dir=args.results_dir, cur=cur)
                mode = TrainMode.LAST
                last_only(model)
                # Apply short cooldown: shrink LR and shorten LAST iters just after push
                try:
                    # reset Adam moments to avoid destabilization
                    optimizer.state.clear()
                    cooldown_lrs_backup = _get_current_lrs(optimizer)
                    _scale_lrs(optimizer, eff_cooldown_scale)
                    last_mode_iters_target = max(1, eff_cooldown_iters)
                    cooldown_scaled = True
                    print(f"[INFO] Applied post-push cooldown: LR x{eff_cooldown_scale}, LAST iters={last_mode_iters_target}")
                except Exception as _e:
                    print(f"[WARN] Post-push cooldown not applied: {_e}")
                # reset early stopping counter after push so model gets fresh patience window
                try:
                    if early_stopping is not None:
                        early_stopping.reset()
                        print(f"[INFO] EarlyStopping counter reset after push (patience={early_stopping.patience})")
                except Exception as _e:
                    print(f"[WARN] Could not reset EarlyStopping after push: {_e}")
            elif mode == TrainMode.LAST:
                train_loss, train_error, train_auc = train_loop_pamil(epoch, model, train_loader, optimizer, args.n_classes, args, writer, loss_fn)
                stop, val_loss, val_error, val_auc, val_nilm_recall = validate_pamil(cur, epoch, model, val_loader, args.n_classes, args,
                    early_stopping, writer, loss_fn, args.results_dir)
                # [ADDED] EarlyStopping: hard-stop training immediately when flag is True
                if stop:
                    break

                # Update visualization
                visualizer.update_training_history(epoch, train_loss, val_loss, train_error, val_error, train_auc, val_auc)
                _maybe_save_best_auc_checkpoint(val_auc, epoch)
                _maybe_save_best_nilm_recall_checkpoint(val_nilm_recall, epoch)
                
                epoch += 1
                iteration += 1
                if iteration >= last_mode_iters_target:
                    # Restore LR if we were in cooldown
                    if cooldown_scaled and cooldown_lrs_backup is not None:
                        _set_lrs(optimizer, cooldown_lrs_backup)
                        cooldown_lrs_backup = None
                        cooldown_scaled = False
                        print("[INFO] Restored LR after post-push cooldown")
                    # If validation hasn't improved beyond pre-push best, rollback
                    try:
                        rollback_delta = float(getattr(configs, 'post_push_rollback_delta', 0.0))
                        disable_on_rb = bool(getattr(configs, 'disable_future_push_on_rollback', True))
                        if 'prepush_best' in locals() and best_val_loss > prepush_best - rollback_delta:
                            if 'prepush_ckpt_path' in locals() and os.path.exists(prepush_ckpt_path):
                                model.load_state_dict(torch.load(prepush_ckpt_path, map_location=device))
                                print(f"[INFO] Rolled back to pre-push checkpoint (best_val {best_val_loss:.4f} vs pre-push {prepush_best:.4f})")
                            else:
                                print("[WARN] No pre-push checkpoint found for rollback")
                            if disable_on_rb:
                                disable_future_push = True
                                print("[INFO] Future pushes disabled after rollback")
                    except Exception as _e:
                        print(f"[WARN] Post-push rollback check failed: {_e}")
                    # reset target to default for next LAST phase (if any)
                    last_mode_iters_target = configs.num_last_layer_iterations
                    mode = TrainMode.JOINT
                    iteration = 0
                
            if epoch >= configs.num_train_epochs:
            # if epoch >= configs.num_train_epochs or stop:
                break

    # --- Report which epochs look best in the recorded history ---
    # Note: early_stopping checkpointing is based on val_loss (see validate_pamil -> EarlyStopping).
    try:
        h = getattr(visualizer, 'history', None) or {}
        epochs = h.get('epoch', [])
        val_losses = h.get('val_loss', [])
        val_aucs = h.get('val_auc', [])
        best_info = {}
        if epochs and val_losses and len(epochs) == len(val_losses):
            i_best_loss = int(np.nanargmin(np.asarray(val_losses, dtype=float)))
            best_info['best_val_loss_epoch'] = int(epochs[i_best_loss])
            best_info['best_val_loss'] = float(val_losses[i_best_loss])
        if epochs and val_aucs and len(epochs) == len(val_aucs):
            i_best_auc = int(np.nanargmax(np.asarray(val_aucs, dtype=float)))
            best_info['best_val_auc_epoch'] = int(epochs[i_best_auc])
            best_info['best_val_auc'] = float(val_aucs[i_best_auc])

        if best_info:
            if getattr(args, 'selection_metric', 'val_auc') == 'val_auc':
                best_info['checkpoint_used_for_eval'] = 'best_val_auc (s_{cur}_best_auc_checkpoint.pt)'
            elif getattr(args, 'selection_metric', 'val_auc') == 'val_loss':
                best_info['checkpoint_used_for_eval'] = 'best_val_loss (s_{cur}_checkpoint.pt)'
            else:
                best_info['checkpoint_used_for_eval'] = 'final_epoch (s_{cur}_final_checkpoint.pt)'
            print(f"[INFO] Best epochs summary (fold {cur}): {best_info}")
            # Save next to training curves for post-hoc inspection
            os.makedirs(visualizer.vis_dir, exist_ok=True)
            with open(os.path.join(visualizer.vis_dir, 'best_epochs.json'), 'w') as f:
                json.dump(best_info, f, indent=2)
    except Exception as _e:
        print(f"[WARN] Could not compute/save best epoch info: {_e}")
    # save the final results
    torch.save(model.state_dict(), os.path.join(args.results_dir, "s_{}_final_checkpoint.pt".format(cur)))
    
    # Load evaluation weights according to selection metric
    sel = getattr(args, 'selection_metric', 'val_auc')
    best_auc_ckpt = os.path.join(args.results_dir, "s_{}_best_auc_checkpoint.pt".format(cur))
    best_loss_ckpt = os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))
    final_ckpt = os.path.join(args.results_dir, "s_{}_final_checkpoint.pt".format(cur))
    if sel == 'val_auc':
        if os.path.exists(best_auc_ckpt):
            print(f"[INFO] Evaluation will load best-val-AUC checkpoint: s_{cur}_best_auc_checkpoint.pt")
            model.load_state_dict(torch.load(best_auc_ckpt, map_location=device))
        elif os.path.exists(best_loss_ckpt):
            print(f"[INFO] best-val-AUC not found; falling back to best-val-loss checkpoint: s_{cur}_checkpoint.pt")
            model.load_state_dict(torch.load(best_loss_ckpt, map_location=device))
        else:
            print(f"[INFO] No best checkpoints found; falling back to final checkpoint: s_{cur}_final_checkpoint.pt")
            model.load_state_dict(torch.load(final_ckpt, map_location=device))
    elif sel == 'val_loss':
        if os.path.exists(best_loss_ckpt):
            print(f"[INFO] Evaluation will load best-val-loss checkpoint: s_{cur}_checkpoint.pt")
            model.load_state_dict(torch.load(best_loss_ckpt, map_location=device))
        else:
            print(f"[INFO] best-val-loss checkpoint not found; falling back to final checkpoint: s_{cur}_final_checkpoint.pt")
            model.load_state_dict(torch.load(final_ckpt, map_location=device))
    else:  # final
        print(f"[INFO] Evaluation will use final-epoch weights: s_{cur}_final_checkpoint.pt")
        model.load_state_dict(torch.load(final_ckpt, map_location=device))

    _, val_error, val_auc, val_iauc, _= summary(model, val_loader, args.n_classes, args.model_type)
    print('Val error: {:.4f}, ROC AUC: {:.4f}'.format(val_error, val_auc))

    results_dict, test_error, test_auc, test_iauc, acc_logger = summary(model, test_loader, args.n_classes, args.model_type)
    print('Test error: {:.4f}, ROC AUC: {:.4f}'.format(test_error, test_auc))
    
    for i in range(args.n_classes):
        acc, correct, count = acc_logger.get_summary(i)  
        print(f'class {i}: acc {acc}, correct {correct}/{count}')
        if writer:
            writer.add_scalar('final/test_class_{}_acc'.format(i), acc, 0)
            
    if writer:
        writer.add_scalar('final/val_error', val_error, 0)
        writer.add_scalar('final/val_auc', val_auc, 0)
        writer.add_scalar('final/val_iauc', val_iauc, 0)
        writer.add_scalar('final/test_error', test_error, 0)
        writer.add_scalar('final/test_auc', test_auc, 0)
        writer.add_scalar('final/test_iauc', test_iauc, 0)
        writer.close()
    
    # Generate visualizations
    print('\nGenerating visualizations...')
    
    # Plot training curves
    visualizer.plot_training_curves()
    visualizer.save_training_history()
    
    # Get predictions for confusion matrix
    model.eval()
    test_predictions = []
    test_labels = []
    test_probabilities = []
    
    with torch.no_grad():
        for batch_idx, (data, label, cors, inst_label, _) in enumerate(test_loader):
            data, label = data.to(device), label.to(device)
            logits, Y_prob, Y_hat, instance_dict = model(data, inst_pred=False)
            
            # Convert to numpy and ensure proper shape
            pred = Y_hat.cpu().numpy()
            label_np = label.cpu().numpy()
            prob = Y_prob.squeeze(0).cpu().numpy()
            
            # Handle scalar values by converting to 1D arrays
            if pred.ndim == 0:
                pred = np.array([pred])
            if label_np.ndim == 0:
                label_np = np.array([label_np])
            if prob.ndim == 0:
                prob = np.array([prob])
                
            test_predictions.extend(pred.tolist())
            test_labels.extend(label_np.tolist())
            test_probabilities.append(prob)
    
    test_predictions = np.array(test_predictions)
    test_labels = np.array(test_labels)
    test_probabilities = np.array(test_probabilities)
    
    # Generate confusion matrix and performance plots
    try:
        if len(test_predictions) > 0 and len(test_labels) > 0:
            visualizer.plot_confusion_matrix(test_labels, test_predictions, "Test Set Confusion Matrix")
            visualizer.plot_class_performance(test_labels, test_predictions, test_probabilities)
            print(f'Visualizations saved to: {visualizer.vis_dir}')
        else:
            print('Warning: No test data available for visualization')
    except Exception as e:
        print(f'Warning: Could not generate confusion matrix visualization: {e}')
        print('Training curves and history still saved successfully')
    
    return results_dict, test_auc, val_auc, 1-test_error, 1-val_error, test_iauc, val_iauc


def train_loop_pamil(epoch, model, loader, optimizer, n_classes, args, writer = None, loss_fn=None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    inst_logger = Accuracy_Logger(n_classes=n_classes)
    
    train_loss = 0.
    train_error = 0.
    train_er_loss = 0.
    train_inst_loss = 0.
    inst_count = 0
    all_inst_label = []
    all_inst_score = []
    bag_prob = np.zeros((len(loader), n_classes))
    bag_labels = np.zeros((len(loader), n_classes))
    print('\n')
    for batch_idx, (data, label, cors, inst_label, _) in enumerate(loader):
        
        data, label = data.to(device), label.to(device)
        label_bn = torch.zeros(n_classes)
        label_bn[label.long()] = 1
        label_bn = label_bn.to(device)
        
        logits, Y_prob, Y_hat, instance_dict = model(data, inst_pred=args.inst_pred, label=label)
        Y_prob = Y_prob.squeeze(0)
        inst_label = inst_label[0]
        score = instance_dict['A_raw'].T

        bag_prob[batch_idx] = Y_prob.detach().cpu().numpy()
        bag_labels[batch_idx] = label_bn.squeeze().detach().cpu().numpy()

        if len(inst_label) > 0:
            all_inst_label.extend(inst_label.tolist() if hasattr(inst_label, 'tolist') else inst_label)
            inst_score = score.detach().cpu().numpy()
            all_inst_score.append(inst_score)

        acc_logger.log(Y_hat, label)
        
        # loss function
        # loss_cls = loss_fn(Y_prob, label.squeeze().float())
        if args.bag_loss == 'ce':
            # CrossEntropyLoss expects raw logits (no softmax) and class-index targets
            target = label.view(-1).long()
            logits_ce = logits if logits.dim() == 2 else logits.unsqueeze(0)
            loss_cls = loss_fn(logits_ce, target)
        else:
            # For BCE/SVM variants, keep legacy behavior (probabilities + one-hot)
            loss_cls = loss_fn(Y_prob, label_bn.squeeze().float())
        
        # # === get the instance loss, v15 ===
        # loss_inst = 0.
        # sample_num = 5
        # inst_loss_fn = nn.functional.binary_cross_entropy
        # inst_score = F.softmax(score, dim=1)  # softmax over the dim of classes
        # for c in range(n_classes):
        #     sample_score, sample_index = torch.topk(inst_score[:, c], sample_num)
        #     inst_label = torch.tensor([label[0, c] for _ in range(sample_num)]).cuda()
        #     loss_inst += inst_loss_fn(sample_score, inst_label.float()) / sample_num
        # loss_inst = loss_inst / n_classes
        # train_inst_loss += loss_inst.item()  # v15

        # === use the inst loss like clam, v16 === 
        total_loss = loss_cls
        if args.w_er != 0:
            loss_er = instance_dict['loss_er']
            total_loss += args.w_er * loss_er
        if args.w_clst != 0:
            loss_clst = instance_dict['loss_clst']
            total_loss += args.w_clst * loss_clst
            
        if args.w_inst != 0 and args.inst_pred:
            loss_inst = instance_dict['loss_inst']
            train_inst_loss += loss_inst.item()
            total_loss += args.w_inst * loss_inst  # v16
        if args.w_proto_clst != 0:
            loss_proto_clst = instance_dict['loss_proto_clst']
            total_loss += args.w_proto_clst * loss_proto_clst
        
        loss_value = total_loss.item()
        train_loss += loss_value
        error = calculate_error(Y_hat, label)
        train_error += error
        
        # backward pass
        total_loss.backward()
        # step
        optimizer.step()
        optimizer.zero_grad()

    # calculate loss and error for epoch
    train_loss /= len(loader)
    train_inst_loss /= len(loader)  # v15
    train_error /= len(loader)
    
    # cal inst_auc and inst_acc
    if len(all_inst_score) > 0:
        all_inst_score = np.concatenate(all_inst_score)
    else:
        all_inst_score = np.zeros((0, n_classes))

    # inst_acc
    if all_inst_score.shape[0] > 0:
        for class_idx in range(n_classes):
            inst_score = all_inst_score[:, class_idx]
            denom = (inst_score.max() - inst_score.min()) + 1e-5
            inst_score = list((inst_score - inst_score.min()) / denom)
            all_inst_score[:,class_idx] = inst_score

        index = np.argmax(all_inst_score,axis=1)
        all_inst_pred = []
        for i in range(all_inst_score.shape[0]):
            idx = index[i]
            if all_inst_score[i][idx] > 0.5:
                all_inst_pred.append(idx)
            else:
                all_inst_pred.append(n_classes)
        inst_acc = accuracy_score(all_inst_label, all_inst_pred)
        print(classification_report(all_inst_label, all_inst_pred, zero_division=1))
    else:
        inst_acc = float('nan')
        print('No instance labels/scores available for train instance metrics in this epoch.')
    
    # inst_auc
    inst_aucs = []
    if len(all_inst_label) > 0 and all_inst_score.shape[0] > 0:
        binary_inst_label = label_binarize(all_inst_label, classes=[i for i in range(n_classes+1)])
        for class_idx in range(n_classes):
            if class_idx in all_inst_label:
                inst_score = all_inst_score[:, class_idx]
                fpr, tpr, _ = roc_curve(binary_inst_label[:, class_idx], inst_score)
                inst_aucs.append(calc_auc(fpr, tpr))
            else:
                inst_aucs.append(float('nan'))
        inst_auc = np.nanmean(np.array(inst_aucs))
    else:
        inst_auc = float('nan')

    # bag-level AUC (aligned with validate_pamil)
    train_aucs = []
    for class_idx in range(n_classes):
        if 1 in bag_labels[:, class_idx]:
            fpr, tpr, _ = roc_curve(bag_labels[:, class_idx], bag_prob[:, class_idx])
            train_aucs.append(calc_auc(fpr, tpr))
        else:
            train_aucs.append(float('nan'))
    train_auc = np.nanmean(np.array(train_aucs))

    print('Epoch: {}, train_loss: {:.4f}, train_error: {:.4f}, train_auc: {:.4f}, inst_auc: {:.4f}'.format(epoch, train_loss, train_error, train_auc, inst_auc))
    for i in range(n_classes):
        acc, correct, count= acc_logger.get_summary(i)
        print(f'class {i}: acc {acc}, correct {correct}/{count}')
        if writer and acc is not None:
            writer.add_scalar('train/class_{}_acc'.format(i), acc, epoch)

    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)
        writer.add_scalar('train/auc', train_auc, epoch)
        writer.add_scalar('train/inst_auc', inst_auc, epoch)
    
    return train_loss, train_error, train_auc
        

def validate_pamil(cur, epoch, model, loader, n_classes, args, early_stopping = None, writer = None, loss_fn = None, results_dir = None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    inst_logger = Accuracy_Logger(n_classes=n_classes)
    val_loss = 0.
    val_error = 0.

    val_inst_loss = 0.
    val_inst_acc = 0.
    inst_count=0
    all_inst_label = []
    all_inst_score = []
    
    prob = np.zeros((len(loader), n_classes))
    labels = np.zeros((len(loader),n_classes))
    
    with torch.no_grad():
        for batch_idx, (data, label, cors, inst_label, _) in enumerate(loader):
            data, label = data.to(device), label.to(device)
            label_bn = torch.zeros(n_classes)
            label_bn[label.long()] = 1
            label_bn = label_bn.to(device)
            
            logits, Y_prob, Y_hat, instance_dict = model(data, inst_pred=True, label=label)
            Y_prob=Y_prob.squeeze(0)
            inst_label = inst_label[0]
            score = instance_dict['A_raw'].T
            
            if len(inst_label) > 0:
                all_inst_label.extend(inst_label.tolist() if hasattr(inst_label, 'tolist') else inst_label)
                inst_score = score.detach().cpu().numpy()
                all_inst_score.append(inst_score)
                
            acc_logger.log(Y_hat, label)
            
            if args.bag_loss == 'ce':
                target = label.view(-1).long()
                logits_ce = logits if logits.dim() == 2 else logits.unsqueeze(0)
                loss_cls = loss_fn(logits_ce, target)
            else:
                loss_cls = loss_fn(Y_prob, label_bn.squeeze().float())
            loss = loss_cls
            if args.w_er != 0:
                loss_er = instance_dict['loss_er']
                loss += args.w_er * loss_er
            if args.w_clst != 0:
                loss_clst = instance_dict['loss_clst']
                loss += args.w_clst * loss_clst
            # [ADDED] Include instance and proto clustering loss (same as train_loss)
            if args.w_inst != 0 and args.inst_pred:
                loss_inst = instance_dict['loss_inst']
                loss += args.w_inst * loss_inst
            if args.w_proto_clst != 0:
                loss_proto_clst = instance_dict['loss_proto_clst']
                loss += args.w_proto_clst * loss_proto_clst
            val_loss += loss.item()

            prob[batch_idx] = Y_prob.cpu().numpy()
            
            labels[batch_idx] = label_bn.squeeze().detach().cpu().numpy()
            
            error = calculate_error(Y_hat, label)
            val_error += error

    val_error /= len(loader)
    val_loss /= len(loader)
    
    # cal inst_auc and inst_acc
    # inst_acc
    all_inst_score = np.concatenate(all_inst_score)
    for class_idx in range(n_classes):
        inst_score = all_inst_score[:, class_idx]
        inst_score = list((inst_score-inst_score.min())/(inst_score.max()-inst_score.min()+1e-5))
        all_inst_score[:,class_idx] = inst_score

    index = np.argmax(all_inst_score,axis=1)
    all_inst_pred = []
    for i in range(all_inst_score.shape[0]):
        idx = index[i]
        if all_inst_score[i][idx]>0.5:
            all_inst_pred.append(idx)
        else:
            all_inst_pred.append(n_classes)
    inst_acc = accuracy_score(all_inst_label, all_inst_pred)
    print(classification_report(all_inst_label, all_inst_pred, zero_division=1))
    
    # Slide-level classification report (binary task: 0=NILM, 1=abnormal)
    try:
        y_true = np.argmax(labels, axis=1)
        y_pred = np.argmax(prob, axis=1)
        print('\nVal Slide-level classification report:')
        print(classification_report(y_true, y_pred, labels=list(range(n_classes)), zero_division=1))
    except Exception as _e:
        print(f"[WARN] Could not print val slide-level classification report: {_e}")
    
    # inst_auc
    inst_aucs = []
    binary_inst_label = label_binarize(all_inst_label, classes=[i for i in range(n_classes+1)])
    for class_idx in range(n_classes):
        if class_idx in all_inst_label:
            inst_score = all_inst_score[:, class_idx]
            # inst_score = list((inst_score-inst_score.min())/(inst_score.max()-inst_score.min()))
            fpr, tpr, _ = roc_curve(binary_inst_label[:, class_idx], inst_score)
            inst_aucs.append(calc_auc(fpr, tpr))
        else:
            inst_aucs.append(float('nan'))
    inst_auc = np.nanmean(np.array(inst_aucs))
    
    aucs = []
    binary_labels = labels # label_binarize(labels, classes=[i for i in range(n_classes)])
    for class_idx in range(n_classes):
        # if class_idx in labels:
        if 1 in labels[:, class_idx]:
            fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], prob[:, class_idx])
            aucs.append(calc_auc(fpr, tpr))
        else:
            aucs.append(float('nan'))

    auc = np.nanmean(np.array(aucs))

    print('\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}, inst_auc: {:.4f}'.format(val_loss, val_error, auc, inst_auc))
    if inst_count > 0:
        val_inst_loss /= inst_count
        for i in range(2):
            acc, correct, count = inst_logger.get_summary(i)
            print('class {} clustering acc {}: correct {}/{}'.format(i, acc, correct, count))
    
    if writer:
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/auc', auc, epoch)
        writer.add_scalar('val/error', val_error, epoch)
        writer.add_scalar('val/inst_auc', inst_auc, epoch)


    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        print(f'class {i}: acc {acc}, correct {correct}/{count}')
        
        if writer and acc is not None:
            writer.add_scalar('val/class_{}_acc'.format(i), acc, epoch)

    # NILM recall (class 0)
    try:
        y_true_slide = np.argmax(labels, axis=1)
        y_pred_slide = np.argmax(prob, axis=1)
        nilm_mask = (y_true_slide == 0)
        nilm_recall = float(np.sum((y_pred_slide == 0) & nilm_mask) / np.sum(nilm_mask)) if np.sum(nilm_mask) > 0 else 0.0
        if writer:
            writer.add_scalar('val/class_0_recall', nilm_recall, epoch)
    except Exception as _e:
        print(f"[WARN] Could not compute NILM recall: {_e}")
        nilm_recall = float('nan')

    if early_stopping:
        assert results_dir
        early_stopping(epoch, auc, model, ckpt_name=os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)))

        if early_stopping.early_stop:
            print("Early stopping")
            return True, val_loss, val_error, auc, nilm_recall

    return False, val_loss, val_error, auc, nilm_recall


def summary(model, loader, n_classes, model_type):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acc_logger = Accuracy_Logger(n_classes=n_classes)
    model.eval()
    test_loss = 0.
    test_error = 0.
    all_inst_label = []
    all_inst_score = []

    all_probs = np.zeros((len(loader), n_classes))
    all_labels = np.zeros((len(loader),n_classes))

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data, label, cors, inst_label, _) in enumerate(loader):
        data, label = data.to(device), label.to(device)
        label_bn = torch.zeros(n_classes)
        label_bn[label.long()] = 1
        label_bn = label_bn.to(device)
        
        inst_label = inst_label[0]
        
        slide_id = slide_ids.iloc[batch_idx]
        with torch.no_grad():
            logits, Y_prob, Y_hat, instance_dict = model(data, inst_pred=False)
            Y_prob=Y_prob.squeeze(0)
        if model_type in ['clam_sb', 'clam_mb', 'PAMIL']:
            score = instance_dict['A_raw'].T
            # score = F.softmax(score,dim=1)
        elif model_type in ['wsod']:
            score = logits
            
        if len(inst_label) > 0:
            all_inst_label.extend(inst_label.tolist() if hasattr(inst_label, 'tolist') else inst_label)
            inst_score = score.detach().cpu().numpy()
            all_inst_score.append(inst_score)

        acc_logger.log(Y_hat, label)
        probs = Y_prob.cpu().numpy()
        all_probs[batch_idx] = probs
        all_labels[batch_idx] = label_bn.squeeze().detach().cpu().numpy()
        
        patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'prob': probs, 'label': label.squeeze().detach().cpu().numpy()}})
        error = calculate_error(Y_hat, label)
        test_error += error

    test_error /= len(loader)
    

    # cal inst_auc and inst_acc
    all_inst_score = np.concatenate(all_inst_score)
    # inst_acc
    for class_idx in range(n_classes):
        inst_score = all_inst_score[:,class_idx]
        inst_score = list((inst_score-inst_score.min())/(inst_score.max()-inst_score.min()))
        all_inst_score[:,class_idx] = inst_score

    index = np.argmax(all_inst_score,axis=1)
    all_inst_pred = []
    for i in range(all_inst_score.shape[0]):
        idx = index[i]
        if all_inst_score[i][idx]>0.5:
            all_inst_pred.append(idx+1)
        else:
            all_inst_pred.append(n_classes)
    inst_acc = accuracy_score(all_inst_label, all_inst_pred)
    print(classification_report(all_inst_label, all_inst_pred,zero_division=1))
    
    inst_aucs = []
    binary_inst_label = label_binarize(all_inst_label, classes=[i for i in range(n_classes+1)])
    for class_idx in range(n_classes):
        if class_idx in all_inst_label:
            inst_score = all_inst_score[:,class_idx]
            # inst_score = list((inst_score-inst_score.min())/(inst_score.max()-inst_score.min()))
            fpr, tpr, _ = roc_curve(binary_inst_label[:, class_idx], inst_score)
            inst_aucs.append(calc_auc(fpr, tpr))
            # inst_score_binary = [1 if i>0.5 else 0 for i in inst_score]
            # inst_accs.append(accuracy_score(binary_inst_label[:, class_idx+1],inst_score_binary))
        else:
            inst_aucs.append(float('nan'))
            # inst_accs.append(float('nan'))

    inst_auc = np.nanmean(np.array(inst_aucs))
    # inst_acc = np.nanmean(np.array(inst_accs))

    aucs = []
    binary_labels = all_labels# label_binarize(all_labels, classes=[i for i in range(n_classes)])
    # all_labels_list = 
    for class_idx in range(n_classes):
        if 1 in all_labels[:, class_idx]:
            fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
            aucs.append(calc_auc(fpr, tpr))
        else:
            aucs.append(float('nan'))

    auc = np.nanmean(np.array(aucs))

    # Slide-level classification report (binary task: 0=NILM, 1=abnormal)
    try:
        y_true = np.argmax(all_labels, axis=1)
        y_pred = np.argmax(all_probs, axis=1)
        print('\nSlide-level classification report:')
        print(classification_report(y_true, y_pred, labels=list(range(n_classes)), zero_division=1))
    except Exception as _e:
        print(f"[WARN] Could not print slide-level classification report: {_e}")


    return patient_results, test_error, auc, inst_auc, acc_logger

