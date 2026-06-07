import os
import numpy as np
from PIL import Image, ImageDraw
import json
try:
    import matplotlib.pyplot as plt
    _HAS_PLT = True
except Exception:
    _HAS_PLT = False

class AttentionVisualizer:
    def __init__(self, save_dir: str):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def create_attention_statistics_plot(self, attention_scores, save_path):
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return None
        a = np.asarray(attention_scores, dtype=float)
        if a.ndim > 1:
            a = a.flatten()
        fig, ax = plt.subplots(figsize=(4,3))
        ax.hist(a, bins=30, color='steelblue')
        ax.set_title('Attention Distribution')
        fig.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close(fig)
        return save_path


def extract_attention_from_model(model, loader, device):
    model.eval()
    results = {}
    with torch.no_grad():
        for batch in loader:
            if len(batch) >=5:
                data, label, cors, inst_label, slide_id = batch[:5]
            else:
                data, label, cors, slide_id = batch[0], batch[1], batch[2], batch[-1]
            sid = slide_id[0] if isinstance(slide_id, (list, tuple)) else str(slide_id)
            data = data.to(device)
            _, probs, pred, inst_dict = model(data)
            A_raw = inst_dict.get('A_raw')
            if A_raw is None:
                continue
            import torch
            A = torch.softmax(A_raw, dim=1)
            pred_cls = int(pred.item())
            att_vec = A[pred_cls].detach().cpu().numpy()
            results[sid] = {
                'attention_scores': att_vec,
                'predictions': pred_cls,
                'true_label': int(label.item()) if hasattr(label, 'item') else int(label[0])
            }
    return results


def create_comprehensive_attention_visualization(slide_path, attention_data, visualizer, patch_size=224):
    # Placeholder: just returns stats path
    stats_path = os.path.join(visualizer.save_dir, os.path.basename(slide_path) + '_stats.png')
    visualizer.create_attention_statistics_plot(attention_data['attention_scores'], stats_path)
    return {'stats_path': stats_path}


# ================= Additional Training Visualization Utilities ================= #
class TrainingVisualizer:
    """Lightweight visualizer for training/validation metrics and confusion matrices.

    This is a simplified stand-in to satisfy existing training code expecting:
        - update_training_history(epoch, train_loss, val_loss, train_err, val_err, train_auc, val_auc)
        - plot_training_curves()
        - save_training_history()
        - plot_confusion_matrix(y_true, y_pred, title)
        - plot_class_performance(y_true, y_pred, y_prob)
        - attribute 'vis_dir'
    """
    def __init__(self, task_name: str, base_dir: str, n_classes: int):
        self.task_name = task_name
        self.vis_dir = os.path.join(base_dir, 'training_vis')
        os.makedirs(self.vis_dir, exist_ok=True)
        self.n_classes = n_classes
        self.history = {
            'epoch': [],
            'train_loss': [], 'val_loss': [],
            'train_error': [], 'val_error': [],
            'train_auc': [], 'val_auc': []
        }
        # epochs at which push happened or is scheduled
        self.push_epochs = []

    def update_training_history(self, epoch, train_loss, val_loss, train_error, val_error, train_auc, val_auc):
        self.history['epoch'].append(int(epoch))
        self.history['train_loss'].append(float(train_loss))
        self.history['val_loss'].append(float(val_loss))
        self.history['train_error'].append(float(train_error))
        self.history['val_error'].append(float(val_error))
        self.history['train_auc'].append(float(train_auc))
        self.history['val_auc'].append(float(val_auc))

    def save_training_history(self):
        path = os.path.join(self.vis_dir, 'training_history.json')
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)
        return path

    def set_push_epochs(self, epochs):
        """Set one or multiple epochs to annotate push moments on curves.

        Parameters
        ----------
        epochs: int | list[int]
            Epoch index or list of indices where prototype push occurs.
        """
        if epochs is None:
            self.push_epochs = []
            return
        if isinstance(epochs, (list, tuple)):
            self.push_epochs = [int(e) for e in epochs]
        else:
            self.push_epochs = [int(epochs)]

    def plot_training_curves(self):
        if not _HAS_PLT:
            print('[WARN] matplotlib not available; skip training curves')
            return None
        if len(self.history['epoch']) == 0:
            return None
        # Loss curve
        fig, ax = plt.subplots(1, 2, figsize=(10,4))
        ax[0].plot(self.history['epoch'], self.history['train_loss'], label='train_loss')
        ax[0].plot(self.history['epoch'], self.history['val_loss'], label='val_loss')
        ax[0].set_title('Loss'); ax[0].legend(); ax[0].grid(alpha=0.3)
        # AUC (or error) curve
        ax[1].plot(self.history['epoch'], self.history['train_auc'], label='train_auc')
        ax[1].plot(self.history['epoch'], self.history['val_auc'], label='val_auc')
        ax[1].set_title('AUC'); ax[1].legend(); ax[1].grid(alpha=0.3)
        # annotate push epochs
        if self.push_epochs:
            for e in self.push_epochs:
                try:
                    ax[0].axvline(x=e, color='red', linestyle='--', linewidth=1, alpha=0.6)
                    ax[1].axvline(x=e, color='red', linestyle='--', linewidth=1, alpha=0.6)
                except Exception:
                    pass
            # add a simple legend handle for push line
            try:
                import matplotlib.lines as mlines
                push_line = mlines.Line2D([], [], color='red', linestyle='--', label='push')
                ax[0].legend(handles=ax[0].get_legend_handles_labels()[0] + [push_line])
                ax[1].legend(handles=ax[1].get_legend_handles_labels()[0] + [push_line])
            except Exception:
                pass
        out_path = os.path.join(self.vis_dir, 'training_curves.png')
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_confusion_matrix(self, y_true, y_pred, title='Confusion Matrix'):
        if not _HAS_PLT:
            print('[WARN] matplotlib not available; skip confusion matrix')
            return None
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred, labels=list(range(self.n_classes)))
        fig, ax = plt.subplots(figsize=(4 + self.n_classes*0.4, 4))
        im = ax.imshow(cm, cmap='Blues')
        ax.set_title(title)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')
        ax.set_xticks(range(self.n_classes))
        ax.set_yticks(range(self.n_classes))
        for (i,j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha='center', va='center', fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        path = os.path.join(self.vis_dir, 'confusion_matrix.png')
        fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
        return path

    def plot_class_performance(self, y_true, y_pred, y_prob):
        if not _HAS_PLT:
            print('[WARN] matplotlib not available; skip class performance plot')
            return None
        # y_prob: shape (N, C)
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_prob is None:
            return None
        n_classes = y_prob.shape[1] if y_prob.ndim == 2 else self.n_classes
        fig, ax = plt.subplots(1, 2, figsize=(10,4))
        # Per-class accuracy
        accs = []
        for c in range(n_classes):
            mask = (y_true == c)
            if mask.sum() == 0:
                accs.append(np.nan)
            else:
                accs.append((y_pred[mask] == c).mean())
        ax[0].bar(range(n_classes), accs, color='steelblue')
        ax[0].set_title('Per-class Accuracy')
        ax[0].set_xlabel('Class'); ax[0].set_ylabel('Acc')
        # Support
        support = [(y_true == c).sum() for c in range(n_classes)]
        ax[1].bar(range(n_classes), support, color='orange')
        ax[1].set_title('Class Support')
        ax[1].set_xlabel('Class'); ax[1].set_ylabel('#Samples')
        path = os.path.join(self.vis_dir, 'class_performance.png')
        fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
        return path


def create_visualizer_for_task(task_name: str, results_dir: str, n_classes: int):
    """Factory expected by core_utils.

    Parameters
    ----------
    task_name: str
        Name of the task (unused except for possible future branching)
    results_dir: str
        Base directory to write visual outputs.
    n_classes: int
        Number of classes for confusion matrix, etc.
    """
    return TrainingVisualizer(task_name, results_dir, n_classes)

