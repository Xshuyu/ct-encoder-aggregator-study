"""Standard KA-FusionMIL training loop."""

import json

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from ..data import get_balanced_dataloaders
from ..evaluation import evaluate_by_patient, get_features_with_labels, plot_tsne
from ..models import build_enhanced_model
from ..utils import to_serializable


def train_enhanced_model(data_root='data', epochs=100, lr=1e-4, slices_per_patient=7,
                        patience=30, model_type='resnet50', aggregation_type='hdmil',
                        use_cosine_annealing=True, cosine_restart_epochs=25,
                        series_policy='largest', dicom_sort='metadata'):
    """训练改进的模型"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_enhanced_model(model_type, slices_per_patient, aggregation_type).to(device)
    train_loader, val_loader, test_loader, class_weights = get_balanced_dataloaders(
        data_root, slices_per_patient=slices_per_patient, model_type=model_type,
        series_policy=series_policy, dicom_sort=dicom_sort,
    )

    # 确保类别权重是Float类型
    class_weights = np.array(class_weights, dtype=np.float32)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    if 'swin' in model_type.lower():
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.05)
        print("使用AdamW优化器，适合Swin Transformer")
    else:
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    if use_cosine_annealing:
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=cosine_restart_epochs,
            T_mult=1,
            eta_min=lr * 0.01
        )
        print(f"使用余弦退火重启调度器，重启周期：{cosine_restart_epochs} epochs")
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=30, factor=0.5)
        print("使用ReduceLROnPlateau调度器")

    best_f1 = 0
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_acc': [], 'val_f1': []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for imgs, labels, _ in train_bar:
            imgs, labels = imgs.to(device), labels.to(device)

            # 确保标签是Long类型
            labels = labels.long()

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()

            if 'swin' in model_type.lower():
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            running_loss += loss.item()

            train_bar.set_postfix(loss=loss.item())

        avg_loss = running_loss / len(train_loader)
        history['train_loss'].append(avg_loss)

        val_acc, val_pre, val_recall, val_f1, val_auc, _, val_metrics = evaluate_by_patient(
            model, val_loader, device, "Validation", model_type=model_type
        )

        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)

        if use_cosine_annealing:
            scheduler.step()
        else:
            scheduler.step(val_f1)

        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - "
              f"Val Acc: {val_acc:.4f} - Val Pre: {val_pre:.4f} - Val Recall: {val_recall:.4f} - "
              f"Val F1: {val_f1:.4f} - Val AUC: {val_auc:.4f} - LR: {current_lr:.2e}")

        if 'lr' not in history:
            history['lr'] = []
        history['lr'].append(current_lr)

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), f'best_enhanced_{model_type}_{aggregation_type}_model.pth')
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(torch.load(f'best_enhanced_{model_type}_{aggregation_type}_model.pth'))

    print("\n" + "="*50)
    print("最终评估结果 (病人级别) - 改进模型")
    print("="*50)

    train_acc, train_pre, train_recall, train_f1, train_auc, _, train_metrics = evaluate_by_patient(
        model, train_loader, device, "Training", save_plots=True, model_type=model_type
    )

    val_acc, val_pre, val_recall, val_f1, val_auc, _, val_metrics = evaluate_by_patient(
        model, val_loader, device, "Validation", save_plots=True, model_type=model_type
    )

    test_acc, test_pre, test_recall, test_f1, test_auc, _, test_metrics = evaluate_by_patient(
        model, test_loader, device, "Testing", save_plots=True, model_type=model_type
    )

    all_metrics = {
        'Training': train_metrics,
        'Validation': val_metrics,
        'Testing': test_metrics
    }
    with open(f'all_patient_metrics_enhanced_{model_type}_{aggregation_type}.json', 'w') as f:
        json.dump(all_metrics, f, indent=4, default=to_serializable)

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Training Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.plot(history['val_f1'], label='Validation F1 Score')
    plt.title('Validation Metrics')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(history['lr'], label='Learning Rate', color='red')
    plt.title('Learning Rate Schedule')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.legend()
    plt.yscale('log')

    plt.tight_layout()
    plt.savefig(f'training_history_enhanced_{model_type}_{aggregation_type}.png')
    plt.close()

    print("\n" + "="*50)
    print("最终指标总结 (病人级别) - 改进模型")
    print("="*50)
    print(f"{'数据集':<10} | {'准确率':>8} | {'精确率':>8} | {'召回率':>8} | {'F1值':>8} | {'AUC':>8} | {'PR AUC':>8}")
    print("-"*70)
    print(f"{'训练集':<10} | {train_metrics['Accuracy']:8.4f} | {train_metrics['Precision']:8.4f} | "
          f"{train_metrics['Recall']:8.4f} | {train_metrics['F1 Score']:8.4f} | {train_metrics['AUC']:8.4f} | {train_metrics['PR AUC']:8.4f}")
    print(f"{'验证集':<10} | {val_metrics['Accuracy']:8.4f} | {val_metrics['Precision']:8.4f} | "
          f"{val_metrics['Recall']:8.4f} | {val_metrics['F1 Score']:8.4f} | {val_metrics['AUC']:8.4f} | {val_metrics['PR AUC']:8.4f}")
    print(f"{'测试集':<10} | {test_metrics['Accuracy']:8.4f} | {test_metrics['Precision']:8.4f} | "
          f"{test_metrics['Recall']:8.4f} | {test_metrics['F1 Score']:8.4f} | {test_metrics['AUC']:8.4f} | {test_metrics['PR AUC']:8.4f}")

    features, labels = get_features_with_labels(model, val_loader, device)
    plot_tsne(features, labels,
              title=f't-SNE Visualization of Validation Features (Enhanced {model_type})',
              save_path=f'val_tsne_enhanced_{model_type}_{aggregation_type}.png')

    return model, history, test_metrics
