"""Attention-regularized training routines."""

import hashlib
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from ..data import get_balanced_dataloaders
from ..evaluation import evaluate_by_patient
from ..models import ImprovedHDMILayer, build_enhanced_model
from ..visualization.paper_figures import (
    generate_figure_3a_from_history,
    generate_figure_3b_training_curves,
    generate_figure_3c_attention_evolution,
    generate_figure_4_kan_splines,
)
from .losses import ImprovedAttentionSupervisionLoss, patient_pairwise_ranking_loss
from .consistency import axial_subbag_consistency_loss, contiguous_subbag_mask
from .contrastive import AxialSubbagProjectionHead, axial_subbag_contrastive_loss
from .ema import ModelEMA


def checkpoint_selection_score(
    rule, macro_f1, roc_auc, reference_f1=None, reference_auc=None,
):
    """Return a preregistered validation-only checkpoint score."""
    if rule == "macro_f1":
        return float(macro_f1)
    if rule == "joint_reference_margin":
        if reference_f1 is None or reference_auc is None:
            raise ValueError("joint_reference_margin requires both reference metrics")
        return min(
            float(macro_f1) - float(reference_f1),
            float(roc_auc) - float(reference_auc),
        )
    raise ValueError(f"Unsupported checkpoint selection rule: {rule}")


def should_evaluate_test(best_val_f1, minimum_val_f1):
    """Return whether a validation-selected checkpoint may access test data."""
    return minimum_val_f1 is None or best_val_f1 >= minimum_val_f1


def describe_test_evaluation_skip(best_val_f1, minimum_val_f1, allow_test_evaluation):
    """Describe a skipped test evaluation without assuming a numeric gate."""
    if not allow_test_evaluation:
        return "Test evaluation disabled; test set not accessed."
    if minimum_val_f1 is None:
        return "Test evaluation skipped; no numeric validation gate was configured."
    return (
        f"Validation gate not passed: {best_val_f1:.4f} < "
        f"{minimum_val_f1:.4f}. Test evaluation skipped."
    )


def train_improved_model(data_root='../data', epochs=100, lr=1e-4,
                        slices_per_patient=17, patience=30,
                        model_type='resnet101', aggregation_type='hdmil',
                        use_cosine_annealing=True, cosine_restart_epochs=25,
                        temperature=1.5, attention_smoothing=0.05,
                        lambda_entropy=0.05, lambda_diversity=0.02,
                        lambda_concentration=0.05,
                        series_policy='largest', dicom_sort='metadata',
                        use_auxiliary=True, classifier_type='basis',
                        use_attention_regularization=True, pooling_type='mean',
                        minimum_val_f1_for_test=None, experiment_name=None,
                        balance_mode='sampler_and_class_weights',
                        axial_subbag_drop_ratio=None, subbag_ce_weight=0.5,
                        consistency_weight=0.2, consistency_temperature=2.0,
                        allow_test_evaluation=True, use_window_calibration=False,
                        use_window_residual_adapter=False,
                        use_cross_window_interaction=False, ema_decay=None,
                        use_axial_contrastive=False, contrastive_weight=0.2,
                        contrastive_temperature=1.0, contrastive_decay_epochs=50,
                        label_smoothing=0.0, ranking_loss_weight=0.0,
                        ranking_temperature=1.0, optimizer_name="auto",
                        weight_decay=0.0, backbone_lr_scale=1.0,
                        sampler_epoch_multiplier=2, selection_rule="macro_f1",
                        selection_reference_f1=None, selection_reference_auc=None,
                        encoder_checkpoint=None, public_residual_checkpoint=None,
                        use_position=False, input_view="triwindow"):
    """改进的训练函数"""

    # 导入必要函数
    from ..models import build_enhanced_model
    from ..data import get_balanced_dataloaders
    from ..evaluation import evaluate_by_patient

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if encoder_checkpoint is not None and public_residual_checkpoint is not None:
        raise ValueError("Choose either public replacement or public residual checkpoint")
    public_checkpoint = encoder_checkpoint or public_residual_checkpoint
    public_encoder_checkpoint_sha256 = None
    if public_checkpoint is not None:
        checkpoint_file = Path(public_checkpoint).expanduser().resolve()
        digest = hashlib.sha256()
        with checkpoint_file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        public_encoder_checkpoint_sha256 = digest.hexdigest()

    if experiment_name:
        checkpoint_path = f'best_{experiment_name}_model.pth'
        history_path = f'{experiment_name}_history.json'
        selection_path = f'{experiment_name}_selection.json'
        projection_path = f'best_{experiment_name}_projector.pth'
    else:
        checkpoint_path = f'best_improved_{model_type}_{aggregation_type}_model.pth'
        history_path = f'improved_history_{model_type}_{aggregation_type}.json'
        selection_path = f'improved_selection_{model_type}_{aggregation_type}.json'
        projection_path = f'best_improved_{model_type}_{aggregation_type}_projector.pth'

    # 构建基础模型
    model = build_enhanced_model(
        model_type, slices_per_patient, aggregation_type,
        use_auxiliary=use_auxiliary, classifier_type=classifier_type,
        pooling_type=pooling_type,
        use_window_calibration=use_window_calibration,
        use_window_residual_adapter=use_window_residual_adapter,
        use_cross_window_interaction=use_cross_window_interaction,
        encoder_checkpoint=encoder_checkpoint,
        public_residual_checkpoint=public_residual_checkpoint,
        use_position=use_position,
    ).to(device)

    # 替换为改进的HDMIL层
    if aggregation_type == 'hdmil':
        old_hdmil = model.hdmil_layer
        model.hdmil_layer = ImprovedHDMILayer(
            feature_dim=old_hdmil.feature_dim,
            num_heads=old_hdmil.num_heads,
            dropout=0.1,
            temperature=temperature,
            attention_smoothing=attention_smoothing
        ).to(device)

    projection_head = None
    if use_axial_contrastive:
        if axial_subbag_drop_ratio is None:
            raise ValueError("axial contrastive learning requires a subbag drop ratio")
        if balance_mode != "sampler_only":
            raise ValueError("axial contrastive learning is registered with sampler_only")
        projection_head = AxialSubbagProjectionHead(
            model.hdmil_layer.feature_dim,
        ).to(device)

    ema = ModelEMA(model, decay=ema_decay) if ema_decay is not None else None

    print(f"\n{'='*60}")
    print(f"🚀 改进模型配置")
    print(f"{'='*60}")
    print(f"初始温度: {temperature}")
    print(f"注意力平滑系数: {attention_smoothing}")
    print(f"熵正则化权重: {lambda_entropy}")
    print(f"多样性权重: {lambda_diversity}")
    print(f"集中度惩罚权重: {lambda_concentration}")
    print(f"EMA decay: {ema_decay if ema_decay is not None else 'disabled'}")
    print(f"{'='*60}\n")

    train_loader, val_loader, test_loader, class_weights = get_balanced_dataloaders(
        data_root, slices_per_patient=slices_per_patient, model_type=model_type,
        series_policy=series_policy, dicom_sort=dicom_sort,
        balance_mode=balance_mode,
        sampler_epoch_multiplier=sampler_epoch_multiplier,
        input_view=input_view,
    )

    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    if ranking_loss_weight < 0.0:
        raise ValueError("ranking_loss_weight must be non-negative")
    if ranking_temperature <= 0.0:
        raise ValueError("ranking_temperature must be positive")
    if backbone_lr_scale <= 0.0:
        raise ValueError("backbone_lr_scale must be positive")

    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    if balance_mode in {'sampler_and_class_weights', 'class_weights_only'}:
        classification_criterion = nn.CrossEntropyLoss(
            weight=class_weights_tensor, label_smoothing=label_smoothing,
        )
    elif balance_mode == 'sampler_only':
        classification_criterion = nn.CrossEntropyLoss(
            label_smoothing=label_smoothing,
        )
    else:
        raise ValueError(f"Unsupported balance mode: {balance_mode}")

    attention_criterion = ImprovedAttentionSupervisionLoss(
        lambda_entropy=lambda_entropy,
        lambda_diversity=lambda_diversity,
        lambda_concentration=lambda_concentration,
        target_entropy=np.log(slices_per_patient) * 0.8  # 目标熵设为理论最大值的80%
    )

    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if projection_head is not None:
        trainable_parameters.extend(projection_head.parameters())
    if backbone_lr_scale == 1.0:
        parameter_groups = trainable_parameters
    else:
        backbone_parameters = [
            parameter for parameter in model.base_model.parameters()
            if parameter.requires_grad
        ]
        backbone_parameter_ids = {id(parameter) for parameter in backbone_parameters}
        head_parameters = [
            parameter for parameter in trainable_parameters
            if id(parameter) not in backbone_parameter_ids
        ]
        parameter_groups = [{"params": head_parameters, "lr": lr}]
        if backbone_parameters:
            parameter_groups.append({
                "params": backbone_parameters,
                "lr": lr * backbone_lr_scale,
            })

    resolved_optimizer = optimizer_name.lower()
    resolved_weight_decay = weight_decay
    if resolved_optimizer == "auto":
        resolved_optimizer = "adamw" if 'swin' in model_type.lower() else "adam"
        if resolved_optimizer == "adamw" and resolved_weight_decay == 0.0:
            resolved_weight_decay = 0.05
    if resolved_optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            parameter_groups, lr=lr, weight_decay=resolved_weight_decay,
        )
    elif resolved_optimizer == "adam":
        optimizer = torch.optim.Adam(
            parameter_groups, lr=lr, weight_decay=resolved_weight_decay,
        )
    else:
        raise ValueError("optimizer_name must be auto, adam, or adamw")

    if use_cosine_annealing:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=cosine_restart_epochs, T_mult=1, eta_min=lr * 0.01
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 'max', patience=10, factor=0.5
        )

    checkpoint_selection_score(
        selection_rule, 0.0, 0.5, selection_reference_f1, selection_reference_auc,
    )
    best_selection_score = float("-inf")
    best_f1 = 0.0
    best_auc = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    history = {
        'train_loss': [],
        'train_cls_loss': [],
        'train_attn_loss': [],
        'train_contrastive_loss': [],
        'train_ranking_loss': [],
        'val_acc': [],
        'val_f1': [],
        'val_auc': [],
        'validation_selection_score': [],
        'lr': [],
        'attention_metrics': [],
        'configuration': {
            'aggregation_type': aggregation_type,
            'use_auxiliary': use_auxiliary,
            'classifier_type': classifier_type,
            'use_position': bool(use_position),
            'input_view': input_view,
            'use_attention_regularization': use_attention_regularization,
            'pooling_type': pooling_type,
            'ema_decay': ema_decay,
            'minimum_val_f1_for_test': minimum_val_f1_for_test,
            'experiment_name': experiment_name,
            'balance_mode': balance_mode,
            'axial_subbag_drop_ratio': axial_subbag_drop_ratio,
            'subbag_ce_weight': subbag_ce_weight,
            'consistency_weight': consistency_weight,
            'consistency_temperature': consistency_temperature,
            'allow_test_evaluation': allow_test_evaluation,
            'use_window_calibration': use_window_calibration,
            'use_window_residual_adapter': use_window_residual_adapter,
            'use_cross_window_interaction': use_cross_window_interaction,
            'use_axial_contrastive': use_axial_contrastive,
            'contrastive_weight': contrastive_weight,
            'contrastive_temperature': contrastive_temperature,
            'contrastive_decay_epochs': contrastive_decay_epochs,
            'label_smoothing': label_smoothing,
            'ranking_loss_weight': ranking_loss_weight,
            'ranking_temperature': ranking_temperature,
            'optimizer_name': resolved_optimizer,
            'weight_decay': resolved_weight_decay,
            'backbone_lr_scale': backbone_lr_scale,
            'sampler_epoch_multiplier': sampler_epoch_multiplier,
            'selection_rule': selection_rule,
            'selection_reference_f1': selection_reference_f1,
            'selection_reference_auc': selection_reference_auc,
            'public_encoder_checkpoint_sha256': public_encoder_checkpoint_sha256,
            'public_residual_checkpoint': public_residual_checkpoint is not None,
        },
    }

    from tqdm import tqdm

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_cls_loss = 0.0
        running_attn_loss = 0.0
        running_contrastive_loss = 0.0
        running_ranking_loss = 0.0
        attention_metrics_epoch = {
            'entropy_loss': [],
            'diversity_loss': [],
            'concentration_loss': [],
            'avg_entropy': [],
            'max_importance': []
        }

        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for imgs, labels, _ in train_bar:
            imgs, labels = imgs.to(device), labels.to(device).long()

            # Classification and attention regularization must share one pass.
            # A second stochastic backbone pass would double the work and make
            # the regularizer act on attention unrelated to these logits.
            contrastive_loss_value = 0.0
            if axial_subbag_drop_ratio is None:
                outputs, attn_weights = model(imgs, return_attention=True)
                cls_loss = classification_criterion(outputs, labels)
            else:
                keep_mask = contiguous_subbag_mask(
                    imgs.shape[0], imgs.shape[1], axial_subbag_drop_ratio, imgs.device,
                )
                if use_axial_contrastive:
                    (
                        outputs, subbag_outputs, attn_weights,
                        full_features, subbag_features,
                    ) = model.forward_axial_subbag(
                        imgs, keep_mask, return_embeddings=True,
                    )
                    decay_fraction = min(
                        1.0, epoch / float(max(1, contrastive_decay_epochs)),
                    )
                    current_contrastive_weight = contrastive_weight * (1.0 - decay_fraction)
                    cls_loss, contrastive_metrics = axial_subbag_contrastive_loss(
                        outputs, subbag_outputs, labels,
                        full_features, subbag_features, projection_head,
                        subbag_ce_weight=subbag_ce_weight,
                        contrastive_weight=current_contrastive_weight,
                        temperature=contrastive_temperature,
                    )
                    contrastive_loss_value = contrastive_metrics["supervised_contrastive"]
                else:
                    outputs, subbag_outputs, attn_weights = model.forward_axial_subbag(
                        imgs, keep_mask,
                    )
                    cls_loss, _ = axial_subbag_consistency_loss(
                        outputs, subbag_outputs, labels,
                        subbag_ce_weight=subbag_ce_weight,
                        consistency_weight=consistency_weight,
                        temperature=consistency_temperature,
                    )

            # 注意力监督损失
            if not use_attention_regularization or attn_weights is None:
                attn_loss = outputs.new_zeros(())
                attn_metrics = {key: 0.0 for key in attention_metrics_epoch}
            else:
                attn_loss, attn_metrics = attention_criterion(attn_weights)

            if ranking_loss_weight > 0.0:
                ranking_loss = patient_pairwise_ranking_loss(
                    outputs, labels, temperature=ranking_temperature,
                )
            else:
                ranking_loss = outputs.new_zeros(())
            total_loss = cls_loss + ranking_loss_weight * ranking_loss
            if use_attention_regularization:
                total_loss = total_loss + attn_loss

            optimizer.zero_grad()
            total_loss.backward()

            if 'swin' in model_type.lower():
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            if ema is not None:
                ema.update(model)

            running_loss += total_loss.item()
            running_cls_loss += cls_loss.item()
            running_attn_loss += attn_loss.item()
            running_contrastive_loss += contrastive_loss_value
            running_ranking_loss += ranking_loss.item()

            for key in attn_metrics:
                attention_metrics_epoch[key].append(attn_metrics[key])

            train_bar.set_postfix({
                'loss': f'{total_loss.item():.4f}',
                'cls': f'{cls_loss.item():.4f}',
                'attn': f'{attn_loss.item():.4f}',
                'entropy': f'{attn_metrics["avg_entropy"]:.4f}',
                'max_imp': f'{attn_metrics["max_importance"]:.4f}'
            })

        avg_loss = running_loss / len(train_loader)
        avg_cls_loss = running_cls_loss / len(train_loader)
        avg_attn_loss = running_attn_loss / len(train_loader)
        avg_contrastive_loss = running_contrastive_loss / len(train_loader)
        avg_ranking_loss = running_ranking_loss / len(train_loader)

        history['train_loss'].append(avg_loss)
        history['train_cls_loss'].append(avg_cls_loss)
        history['train_attn_loss'].append(avg_attn_loss)
        history['train_contrastive_loss'].append(avg_contrastive_loss)
        history['train_ranking_loss'].append(avg_ranking_loss)

        avg_attn_metrics = {
            key: np.mean(values)
            for key, values in attention_metrics_epoch.items()
        }
        history['attention_metrics'].append(avg_attn_metrics)

        # 验证
        evaluation_model = ema.model if ema is not None else model
        val_acc, val_pre, val_recall, val_f1, val_auc, _, val_metrics = evaluate_by_patient(
            evaluation_model, val_loader, device, "Validation", model_type=model_type
        )

        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)

        current_selection_score = checkpoint_selection_score(
            selection_rule, val_f1, val_auc,
            selection_reference_f1, selection_reference_auc,
        )
        history['validation_selection_score'].append(current_selection_score)
        if use_cosine_annealing:
            scheduler.step()
        else:
            scheduler.step(current_selection_score)

        current_lr = optimizer.param_groups[0]['lr']
        history['lr'].append(current_lr)

        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"Loss: {avg_loss:.4f} (Cls: {avg_cls_loss:.4f}, Attn: {avg_attn_loss:.4f})")
        if use_axial_contrastive:
            print(f"Supervised contrastive loss: {avg_contrastive_loss:.4f}")
        if ranking_loss_weight > 0.0:
            print(f"Patient ranking loss: {avg_ranking_loss:.4f}")
        print(f"Attention - Entropy: {avg_attn_metrics['avg_entropy']:.4f}, "
              f"Diversity: {avg_attn_metrics['diversity_loss']:.4f}, "
              f"Max Importance: {avg_attn_metrics['max_importance']:.4f}")
        print(f"Val - Acc: {val_acc:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")
        status = f"LR: {current_lr:.2e}"
        if aggregation_type == 'hdmil':
            status += f", Temp: {model.hdmil_layer.temperature.item():.4f}"
        print(status)

        if current_selection_score > best_selection_score:
            best_selection_score = current_selection_score
            best_f1 = val_f1
            best_auc = val_auc
            best_epoch = epoch + 1
            torch.save(evaluation_model.state_dict(), checkpoint_path)
            if projection_head is not None:
                torch.save(projection_head.state_dict(), projection_path)
            epochs_no_improve = 0
            print(
                "✅ 最佳模型已保存 "
                f"(rule={selection_rule}, score={best_selection_score:.4f}, "
                f"F1={best_f1:.4f}, AUC={best_auc:.4f})"
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n早停触发 at epoch {epoch+1}")
                break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # Retain validation metrics from the selected checkpoint, not the last epoch.
    selected_val = evaluate_by_patient(
        model, val_loader, device, "Validation", model_type=model_type
    )
    history['best_epoch'] = best_epoch
    history['best_val_f1'] = float(best_f1)
    history['selected_val_auc'] = float(selected_val[-1]['AUC'])
    history['best_selection_score'] = float(best_selection_score)
    history['checkpoint_selection_rule'] = selection_rule
    with open(history_path, 'w') as file:
        json.dump(
            history,
            file,
            indent=4,
            default=lambda value: float(value) if isinstance(value, np.floating) else value,
        )

    validation_gate_passed = should_evaluate_test(best_f1, minimum_val_f1_for_test)
    test_was_run = allow_test_evaluation and validation_gate_passed
    scalar_metric_keys = ('Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC', 'PR AUC')
    selection = {
        'experiment_name': experiment_name,
        'pooling_type': pooling_type,
        'best_epoch': best_epoch,
        'best_validation_macro_f1': float(best_f1),
        'checkpoint_selection_rule': selection_rule,
        'checkpoint_selection_score': float(best_selection_score),
        'selection_reference_metrics': {
            'F1 Score': selection_reference_f1,
            'AUC': selection_reference_auc,
        },
        'minimum_validation_macro_f1_for_test': minimum_val_f1_for_test,
        'test_was_run': test_was_run,
        'validation_gate_passed': validation_gate_passed,
        'test_evaluation_enabled': allow_test_evaluation,
        'public_encoder_checkpoint_sha256': public_encoder_checkpoint_sha256,
        'selected_validation_metrics': {
            key: float(selected_val[-1][key]) for key in scalar_metric_keys
        },
    }

    test_metrics = None
    if test_was_run:
        print("\n" + "="*60)
        print("Validation gate passed; evaluating the test set once")
        print("="*60)
        *_, test_metrics = evaluate_by_patient(
            model, test_loader, device, "Testing", save_plots=True, model_type=model_type
        )
        selection['test_metrics'] = {
            key: float(test_metrics[key]) for key in scalar_metric_keys
        }
    else:
        print(
            describe_test_evaluation_skip(
                best_f1, minimum_val_f1_for_test, allow_test_evaluation
            )
        )

    with open(selection_path, 'w') as file:
        json.dump(selection, file, indent=4)

    return model, history, test_metrics


def train_improved_model_fixed(
    data_root='../data',
    epochs=200,
    lr=5e-5,
    slices_per_patient=55,
    patience=50,
    model_type='resnet101',
    aggregation_type='hdmil',
    series_policy='largest',
    dicom_sort='metadata',
    use_cosine_annealing=True,
    cosine_restart_epochs=25,
    temperature=1.5,
    attention_smoothing=0.05,
    lambda_entropy=0.05,
    lambda_diversity=0.02,
    lambda_concentration=0.05,
    save_figures=True,  # 新增：是否生成图表
    use_sparse=True,
    figures_dir='paper_figures'  # 新增：图表保存目录
):
    """
    改进的训练函数，带自动图表生成

    新增功能：
    1. 保存最优模型时自动生成Figure 3A/B/C/4
    2. 记录详细的训练曲线用于分析
    3. 在验证性能提升时触发图表更新
    """

    # 导入必要函数
    from ..models import build_enhanced_model
    from ..data import get_balanced_dataloaders
    from ..evaluation import evaluate_by_patient

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    print(f"\n{'='*60}")
    print(f"🔧 训练配置")
    print(f"{'='*60}")
    print(f"模型类型: {model_type}")
    print(f"切片数量: {slices_per_patient}")
    print(f"训练轮数: {epochs}")
    print(f"学习率: {lr}")
    print(f"温度初始值: {temperature}")
    print(f"注意力平滑: {attention_smoothing}")
    print(f"损失权重: λ_e={lambda_entropy}, λ_d={lambda_diversity}, λ_c={lambda_concentration}")
    print(f"自动生成图表: {save_figures}")
    if save_figures:
        print(f"图表保存路径: {figures_dir}")
    print(f"{'='*60}\n")

    # 创建图表保存目录
    if save_figures:
        os.makedirs(figures_dir, exist_ok=True)

    # ==================== 构建模型 ====================

    model = build_enhanced_model(model_type, slices_per_patient, aggregation_type).to(device)

    # 替换为增强版HDMIL（需要确保ImprovedHDMILayer已定义）
    old_hdmil = model.hdmil_layer

    # 导入增强版HDMIL
    try:
        from ..models.attention import ImprovedHDMILayer
        from .losses import ImprovedAttentionSupervisionLoss
    except:
        print("⚠️ 警告：无法导入ImprovedHDMILayer，使用原始HDMIL")
        ImprovedHDMILayer = None
        ImprovedAttentionSupervisionLoss = None

    if ImprovedHDMILayer:
        model.hdmil_layer = ImprovedHDMILayer(
            feature_dim=old_hdmil.feature_dim,
            num_heads=old_hdmil.num_heads,
            dropout=0.1,
            temperature=temperature,
            attention_smoothing=attention_smoothing
        ).to(device)
        print("✅ 使用 ImprovedHDMILayer")

    # ==================== 数据加载 ====================

    train_loader, val_loader, test_loader, class_weights = get_balanced_dataloaders(
        data_root, slices_per_patient=slices_per_patient, model_type=model_type,
        series_policy=series_policy, dicom_sort=dicom_sort,
        balance_mode='sampler_and_class_weights',
    )

    # ==================== 损失函数和优化器 ====================

    # 分类损失
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    classification_criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    # 注意力监督损失
    if ImprovedAttentionSupervisionLoss:
        attention_criterion = ImprovedAttentionSupervisionLoss(
            lambda_entropy=lambda_entropy,
            lambda_diversity=lambda_diversity,
            lambda_concentration=lambda_concentration,
            target_entropy=0.6
        )
        print("✅ 使用 ImprovedAttentionSupervisionLoss")
    else:
        # 使用简单版本
        attention_criterion = lambda x: (torch.tensor(0.0), {
            'entropy_loss': 0, 'diversity_loss': 0, 'concentration_loss': 0,
            'avg_entropy': 0, 'max_importance': 0, 'target_entropy': 0
        })

    # 优化器
    if 'swin' in model_type.lower():
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=0.01
        )
    else:
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=0.01
        )

    # 学习率调度器
    if use_cosine_annealing:
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=cosine_restart_epochs, T_mult=1, eta_min=lr * 0.01
        )
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 'max', patience=10, factor=0.5
        )

    # ==================== 训练循环 ====================

    best_f1 = 0
    epochs_no_improve = 0

    # 详细的训练历史（用于生成图表）
    history = {
        'train_loss': [],
        'train_cls_loss': [],
        'train_attn_loss': [],
        'val_acc': [],
        'val_f1': [],
        'val_precision': [],
        'val_recall': [],
        'val_auc': [],
        'lr': [],
        'temperature': [],  # 记录温度变化
        'attention_metrics': [],
        'epoch_checkpoints': []  # 记录重要的epoch
    }

    print(f"\n{'='*60}")
    print(f"🚀 开始训练")
    print(f"{'='*60}\n")

    for epoch in range(epochs):
        # ========== 训练阶段 ==========
        model.train()
        running_loss = 0.0
        running_cls_loss = 0.0
        running_attn_loss = 0.0

        attention_metrics_epoch = {
            'entropy_loss': [],
            'diversity_loss': [],
            'concentration_loss': [],
            'avg_entropy': [],
            'max_importance': [],
            'target_entropy': []
        }

        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for imgs, labels, _ in train_bar:
            imgs, labels = imgs.to(device), labels.to(device).long()

            # Keep logits and supervised attention on one stochastic pass.
            outputs, attn_weights = model(imgs, return_attention=True)


            # 分类损失
            cls_loss = classification_criterion(outputs, labels)

            # 注意力监督损失
            attn_loss, attn_metrics = attention_criterion(attn_weights)

            # 总损失
            total_loss = cls_loss + attn_loss

            # 反向传播
            optimizer.zero_grad()
            total_loss.backward()

            if 'swin' in model_type.lower():
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            # 记录
            running_loss += total_loss.item()
            running_cls_loss += cls_loss.item()
            running_attn_loss += attn_loss.item()

            for key in attn_metrics:
                attention_metrics_epoch[key].append(attn_metrics[key])

            train_bar.set_postfix({
                'loss': f'{total_loss.item():.4f}',
                'cls': f'{cls_loss.item():.4f}',
                'attn': f'{attn_loss.item():.4f}'
            })

        # 计算平均值
        avg_loss = running_loss / len(train_loader)
        avg_cls_loss = running_cls_loss / len(train_loader)
        avg_attn_loss = running_attn_loss / len(train_loader)

        history['train_loss'].append(avg_loss)
        history['train_cls_loss'].append(avg_cls_loss)
        history['train_attn_loss'].append(avg_attn_loss)

        avg_attn_metrics = {
            key: np.mean(values) if len(values) > 0 else 0
            for key, values in attention_metrics_epoch.items()
        }
        history['attention_metrics'].append(avg_attn_metrics)

        # ========== 验证阶段 ==========
        val_acc, val_precision, val_recall, val_f1, val_auc, _, val_metrics = evaluate_by_patient(
            model, val_loader, device, "Validation", model_type=model_type
        )

        history['val_acc'].append(val_acc)
        history['val_precision'].append(val_precision)
        history['val_recall'].append(val_recall)
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)

        # 更新学习率
        if use_cosine_annealing:
            scheduler.step()
        else:
            scheduler.step(val_f1)

        current_lr = optimizer.param_groups[0]['lr']
        history['lr'].append(current_lr)

        # 记录温度参数
        if hasattr(model.hdmil_layer, 'temperature'):
            current_temp = model.hdmil_layer.temperature.item()
            history['temperature'].append(current_temp)
        else:
            history['temperature'].append(temperature)

        # ========== 打印信息 ==========
        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"Loss: {avg_loss:.4f} (Cls: {avg_cls_loss:.4f}, Attn: {avg_attn_loss:.4f})")
        print(f"Attention - Entropy: {avg_attn_metrics['avg_entropy']:.4f}, "
              f"Max Importance: {avg_attn_metrics['max_importance']:.4f}")
        print(f"Val - Acc: {val_acc:.4f}, Precision: {val_precision:.4f}, "
              f"Recall: {val_recall:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")
        print(f"LR: {current_lr:.2e}, Temp: {history['temperature'][-1]:.4f}")

        # ========== 保存最优模型 + 生成图表 ==========
        if val_f1 > best_f1 + 0.001:  # 最小改进阈值
            best_f1 = val_f1
            best_epoch = epoch + 1

            # 保存模型
            model_path = f'best_improved_{model_type}_{aggregation_type}_model.pth'
            torch.save(model.state_dict(), model_path)

            epochs_no_improve = 0
            print(f"✅ 最佳模型已保存 (F1: {best_f1:.4f})")

            # 记录checkpoint
            history['epoch_checkpoints'].append({
                'epoch': best_epoch,
                'f1': best_f1,
                'acc': val_acc,
                'auc': val_auc
            })

            # ========== 🎨 自动生成论文图表 ==========
            if save_figures and best_f1 > 0.85:  # 只在性能足够好时生成
                print(f"\n{'='*60}")
                print(f"🎨 生成论文图表...")
                print(f"{'='*60}")

                try:
                    # Figure 3A: Temperature曲线（使用历史数据）
                    generate_figure_3a_from_history(
                        history,
                        current_temp=history['temperature'][-1],
                        save_path=os.path.join(figures_dir, f'figure_3a_temperature_epoch{best_epoch}.png')
                    )

                    # Figure 3B: 训练曲线（展示precision/recall/f1）
                    generate_figure_3b_training_curves(
                        history,
                        save_path=os.path.join(figures_dir, f'figure_3b_training_curves_epoch{best_epoch}.png')
                    )

                    # Figure 3C: 注意力质量演化
                    generate_figure_3c_attention_evolution(
                        history,
                        save_path=os.path.join(figures_dir, f'figure_3c_attention_quality_epoch{best_epoch}.png')
                    )

                    # Figure 4: KAN样条函数
                    if hasattr(model, 'ka_classifier'):
                        generate_figure_4_kan_splines(
                            model,
                            save_path=os.path.join(figures_dir, f'figure_4_kan_splines_epoch{best_epoch}.png')
                        )

                    print(f"✅ 图表已保存到: {figures_dir}/")

                except Exception as e:
                    print(f"⚠️ 图表生成失败: {e}")

                print(f"{'='*60}\n")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n早停触发 at epoch {epoch+1}")
                break

    # ==================== 训练结束 ====================

    print(f"\n{'='*60}")
    print(f"训练完成!")
    print(f"{'='*60}")
    print(f"最佳 Epoch: {best_epoch}")
    print(f"最佳 F1: {best_f1:.4f}")
    print(f"{'='*60}\n")

    # 加载最佳模型
    model.load_state_dict(torch.load(
        f'best_improved_{model_type}_{aggregation_type}_model.pth',
        weights_only=True
    ))

    # ==================== 最终评估 ====================

    print(f"\n{'='*60}")
    print(f"最终评估")
    print(f"{'='*60}")

    test_acc, test_pre, test_recall, test_f1, test_auc, _, test_metrics = evaluate_by_patient(
        model, test_loader, device, "Testing", save_plots=True, model_type=model_type
    )

    # 保存训练历史
    with open(f'improved_history_{model_type}_{aggregation_type}.json', 'w') as f:
        json.dump(history, f, indent=4, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x)

    print(f"\n📊 最终测试集性能:")
    print(f"  Accuracy: {test_metrics['Accuracy']:.4f}")
    print(f"  Precision: {test_metrics['Precision']:.4f}")
    print(f"  Recall: {test_metrics['Recall']:.4f}")
    print(f"  F1 Score: {test_metrics['F1 Score']:.4f}")
    print(f"  AUC: {test_metrics['AUC']:.4f}")
    print(f"  PR-AUC: {test_metrics['PR AUC']:.4f}")

    # ==================== 生成最终版论文图表 ====================

    if save_figures:
        print(f"\n{'='*60}")
        print(f"🎨 生成最终版论文图表...")
        print(f"{'='*60}")

        try:
            # 最终版本（不带epoch后缀）
            generate_figure_3a_from_history(
                history,
                current_temp=history['temperature'][-1],
                save_path=os.path.join(figures_dir, 'figure_3a_temperature_final.png')
            )

            generate_figure_3b_training_curves(
                history,
                save_path=os.path.join(figures_dir, 'figure_3b_training_curves_final.png')
            )

            generate_figure_3c_attention_evolution(
                history,
                save_path=os.path.join(figures_dir, 'figure_3c_attention_quality_final.png')
            )

            if hasattr(model, 'ka_classifier'):
                generate_figure_4_kan_splines(
                    model,
                    save_path=os.path.join(figures_dir, 'figure_4_kan_splines_final.png')
                )

            print(f"✅ 最终图表已保存!")

        except Exception as e:
            print(f"⚠️ 最终图表生成失败: {e}")

    # ⚠️ 关键修复：返回3个值
    return model, history, test_metrics
