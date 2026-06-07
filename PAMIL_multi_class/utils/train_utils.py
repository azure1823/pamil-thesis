import torch
from enum import Enum
import numpy as np
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler, RandomSampler, SequentialSampler, sampler
import torch.nn as nn
import torch.optim as optim
import collections
from itertools import islice
import math
from dataclasses import dataclass, field


class TrainMode(Enum):
    WARM = 'warm'
    JOINT = 'joint'
    PUSH = 'push'
    LAST = 'last_only'
    

def _freeze_layer(layer):
    for p in layer.parameters():
        p.requires_grad = False

def _unfreeze_layer(layer):
    for p in layer.parameters():
        p.requires_grad = True
        
def warm_only(model):
    model.proto.requires_grad = False
    _unfreeze_layer(model.attention_net)
    _unfreeze_layer(model.fc)
    _unfreeze_layer(model.classifiers)
    if model.proto_pred:
        _unfreeze_layer(model.proto_pred_classifier)

def joint(model):
    model.proto.requires_grad = False
    # model.proto.requires_grad = True
    _unfreeze_layer(model.attention_net)
    _unfreeze_layer(model.fc)
    _unfreeze_layer(model.classifiers)
    if model.proto_pred:
        _unfreeze_layer(model.proto_pred_classifier)

def last_only(model):
    model.proto.requires_grad = False
    _unfreeze_layer(model.attention_net)
    _freeze_layer(model.fc)
    _unfreeze_layer(model.classifiers)
    if model.proto_pred:
        _unfreeze_layer(model.proto_pred_classifier)


@dataclass(frozen=False)
class Settings:
    # lr and optimizer settings
    warm_optimizer_lrs:dict
    warm_lr_gamma: float
    
    joint_optimizer_lrs: dict
    joint_lr_step_size: int
    joint_lr_gamma: float
    last_layer_optimizer_lr: dict
    
    coef_crs_ent: float = 1
    coef_clst: float = 0.2
    coef_sep: float = -0.02
    coef_l1: float = 1e-2

    # epoch_set - Optimized for 70 epochs with proper push timing
    num_train_epochs=70
    num_last_layer_iterations=30
    # Push later to give the model more time to settle before prototype relocation
    push_start: int = 20
    num_warm_epochs:int = 15
    # Use a single push by default (second push proved harmful in validation)
    push_epochs = [20]
    # post-push cooldown / stabilization settings
    # scale applied to optimizer LRs immediately after push (multiply current LR by this)
    post_push_lr_scale: float = 0.001
    # number of LAST iterations (mini-epochs) to run after push with scaled LR
    post_push_last_iters: int = 5
    # early-stopping patience to use after push (do not set too small)
    post_push_patience: int = 8

                   
def get_settings():
    return Settings(
        # joint mode setting
        joint_optimizer_lrs={
            # 安定性重視（MHA/プロトタイプ併用時の暴れを抑制）
            'metric_net': 5e-4,
            'prototype_vectors': 3e-3,
            'attention': 1e-3,
            'last_layer': 5e-4,
        },
        joint_lr_step_size=10,
        joint_lr_gamma=0.8,  # from 
        
        # warm up setting 
        warm_optimizer_lrs={
            # ウォームアップはやや高めだが保守的に
            'metric_net': 1e-3,
            'prototype_vectors': 3e-3,
            'attention': 1.5e-3,
            'last_layer': 1e-3,
        },
        warm_lr_gamma=0.95,
        
        # last only setting
        last_layer_optimizer_lr={
            # 最終段は微調整レベル
            'attention': 5e-4,
            'last_layer': 5e-4,
        },
        )