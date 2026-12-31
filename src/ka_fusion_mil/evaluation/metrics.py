"""Patient-level metrics and diagnostic plots."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from ..utils import to_serializable


def evaluate_by_patient(model, dataloader, device, dataset_name="", save_plots=False, model_type="resnet50"):
    """以病人为单位评估模型性能 - 修复版本"""
    model.eval()

    # 存储病人级别的预测结果
    patient_results = {}

    with torch.no_grad():
        for imgs, labels, patient_ids in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)

            # 前向传播 - 这里输入已经是每个病人的7个切片
            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)

            # 直接存储每个病人的预测结果
            for i in range(len(preds)):
                patient_id = patient_ids[i]
                patient_results[patient_id] = {
                    'pred': preds[i].item(),
                    'prob': probs[i].cpu().numpy(),
                    'logits': outputs[i].cpu().numpy(),
                    'label': labels[i].item()
                }

    # 提取病人级别的结果
    patient_preds = []
    patient_labels = []
    patient_probs = []

    for patient_id, data in patient_results.items():
        patient_preds.append(data['pred'])
        patient_labels.append(data['label'])
        patient_probs.append(data['prob'])

    # 计算指标
    acc = np.mean(np.array(patient_preds) == np.array(patient_labels))
    f1 = f1_score(patient_labels, patient_preds, average='macro', zero_division=0)

    # 对于多分类问题，计算每个类别的ROC曲线和AUC
    n_classes = len(np.unique(patient_labels))
    auc_scores = []
    fpr_dict = {}
    tpr_dict = {}

    if n_classes > 2:
        # 多分类 - 使用一对多方法计算每个类别的AUC
        for i in range(n_classes):
            # 将当前类别作为正类，其他类别作为负类
            y_true_binary = (np.array(patient_labels) == i).astype(int)
            y_score_binary = [p[i] for p in patient_probs]

            if len(np.unique(y_true_binary)) > 1:  # 确保有正负样本
                fpr, tpr, _ = roc_curve(y_true_binary, y_score_binary)
                auc_score = roc_auc_score(y_true_binary, y_score_binary)
                auc_scores.append(auc_score)
                fpr_dict[i] = fpr
                tpr_dict[i] = tpr
            else:
                auc_scores.append(0.5)  # 如果只有一个类别，AUC设为0.5
    else:
        # 二分类
        if len(set(patient_labels)) > 1:  # 确保有两个类别
            fpr, tpr, _ = roc_curve(patient_labels, [p[1] for p in patient_probs])
            auc_score = roc_auc_score(patient_labels, [p[1] for p in patient_probs])
            auc_scores.append(auc_score)
            fpr_dict[0] = fpr
            tpr_dict[0] = tpr
        else:
            auc_scores.append(0.5)

    # 计算平均AUC
    mean_auc = np.mean(auc_scores) if auc_scores else 0.5

    # 计算其他指标
    report = classification_report(patient_labels, patient_preds, output_dict=True, zero_division=0)
    precision = report['macro avg']['precision']
    recall = report['macro avg']['recall']

    # 绘制混淆矩阵
    cm = confusion_matrix(patient_labels, patient_preds)
    plt.figure(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[f'class{i}' for i in range(n_classes)])
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title(f"Confusion Matrix\nAcc: {acc:.4f}, F1: {f1:.4f}")

    if save_plots:
        plt.savefig(f'{dataset_name.lower()}_patient_confusion_matrix_{model_type}.png')
    plt.close()

    # 绘制ROC曲线
    plt.figure(figsize=(8, 6))
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown'][:n_classes]

    for i in range(n_classes):
        if i in fpr_dict and i in tpr_dict:
            plt.plot(fpr_dict[i], tpr_dict[i], color=colors[i], lw=2,
                    label=f'Class {i} (AUC = {auc_scores[i]:.4f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{dataset_name} ROC (Mean AUC = {mean_auc:.4f})')
    plt.legend(loc="lower right")
    if save_plots:
        plt.savefig(f'{dataset_name.lower()}_patient_roc_curve_{model_type}.png')
    plt.close()

    # 计算PR AUC
    pr_auc_scores = []
    if n_classes > 2:
        # 多分类 - 使用一对多方法计算每个类别的PR AUC
        for i in range(n_classes):
            y_true_binary = (np.array(patient_labels) == i).astype(int)
            y_score_binary = [p[i] for p in patient_probs]

            if len(np.unique(y_true_binary)) > 1:  # 确保有正负样本
                precision_vals, recall_vals, _ = precision_recall_curve(y_true_binary, y_score_binary)
                pr_auc = auc(recall_vals, precision_vals)
                pr_auc_scores.append(pr_auc)
            else:
                pr_auc_scores.append(0.0)
    else:
        # 二分类
        if len(set(patient_labels)) > 1:
            precision_vals, recall_vals, _ = precision_recall_curve(patient_labels, [p[1] for p in patient_probs])
            pr_auc = auc(recall_vals, precision_vals)
            pr_auc_scores.append(pr_auc)
        else:
            pr_auc_scores.append(0.0)

    mean_pr_auc = np.mean(pr_auc_scores) if pr_auc_scores else 0.0

    # 创建指标字典
    metrics = {
        'Accuracy': acc,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'AUC': mean_auc,
        'PR AUC': mean_pr_auc,
        'Class AUC': auc_scores,
        'Class PR AUC': pr_auc_scores,
        'fpr': fpr_dict,
        'tpr': tpr_dict,
        'Per Patient': patient_results,
    }

    # 创建仅包含标量指标的字典用于热图
    heatmap_metrics = {
        'Accuracy': acc,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'AUC': mean_auc,
        'PR AUC': mean_pr_auc
    }

    plt.figure(figsize=(8, 3))
    sns.heatmap(pd.DataFrame([heatmap_metrics]), annot=True, cmap='Blues', fmt='.4f')
    plt.title(f'{dataset_name} evaluate')
    if save_plots:
        plt.savefig(f'{dataset_name.lower()}_patient_metrics_heatmap_{model_type}.png')
    plt.close()

    # 打印分类报告
    print(f"\n{dataset_name} Classification Report:")
    print(classification_report(patient_labels, patient_preds, zero_division=0))

    # 保存指标到文件
    metrics['Classification Report'] = report
    with open(f'{dataset_name.lower()}_patient_metrics_{model_type}.json', 'w') as f:
        json.dump(metrics, f, indent=4, default=to_serializable)

    return acc, precision, recall, f1, mean_auc, cm, metrics
