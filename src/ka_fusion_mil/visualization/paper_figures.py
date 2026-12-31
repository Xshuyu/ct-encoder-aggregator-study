"""Publication-oriented training and KAN plots."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from matplotlib.gridspec import GridSpec


def generate_figure_3a_from_history(history, current_temp, save_path):
    """
    Figure 3A: Temperature与性能关系（基于训练历史推断）
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))

    epochs = range(1, len(history['val_f1']) + 1)

    # 主轴：F1-Score
    color = 'tab:blue'
    ax1.set_xlabel('Epoch', fontsize=14, fontweight='bold')
    ax1.set_ylabel('F1-Score', color=color, fontsize=14, fontweight='bold')
    ax1.plot(epochs, history['val_f1'], marker='o', linewidth=2,
             markersize=4, color=color, label='Val F1', alpha=0.8)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3)

    # 标记最优点
    best_idx = np.argmax(history['val_f1'])
    best_f1 = history['val_f1'][best_idx]
    ax1.scatter([best_idx+1], [best_f1], s=200, c='red', marker='*',
                zorder=5, edgecolors='black', linewidths=2)
    ax1.annotate(f'Best\nEpoch {best_idx+1}\nF1={best_f1:.4f}',
                xy=(best_idx+1, best_f1), xytext=(best_idx+10, best_f1-0.05),
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', lw=2))

    # 次轴：Temperature
    if 'temperature' in history and len(history['temperature']) > 0:
        ax2 = ax1.twinx()
        color = 'tab:orange'
        ax2.set_ylabel('Temperature (τ)', color=color, fontsize=14, fontweight='bold')
        ax2.plot(epochs, history['temperature'], linewidth=2,
                color=color, linestyle='--', label='Temperature', alpha=0.8)
        ax2.tick_params(axis='y', labelcolor=color)
        ax2.axhline(current_temp, color='red', linestyle=':', linewidth=2,
                   label=f'Final τ={current_temp:.3f}')
        ax2.legend(loc='upper right', fontsize=10)

    ax1.legend(loc='lower left', fontsize=10)
    plt.title('Figure 3A: Training Progress & Temperature Evolution',
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✅ Figure 3A saved: {os.path.basename(save_path)}")


def generate_figure_3b_training_curves(history, save_path):
    """
    Figure 3B: 训练曲线（Precision/Recall/F1）
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(1, len(history['val_f1']) + 1)

    # 子图1: Loss曲线
    ax = axes[0, 0]
    ax.plot(epochs, history['train_loss'], label='Train Loss', linewidth=2, color='blue')
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Loss', fontweight='bold')
    ax.set_title('Training Loss', fontweight='bold', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 子图2: Accuracy
    ax = axes[0, 1]
    ax.plot(epochs, history['val_acc'], label='Val Accuracy', linewidth=2, color='green')
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Accuracy', fontweight='bold')
    ax.set_title('Validation Accuracy', fontweight='bold', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 子图3: F1/Precision/Recall
    ax = axes[1, 0]
    ax.plot(epochs, history['val_f1'], label='F1-Score', linewidth=2.5, color='steelblue')
    ax.plot(epochs, history['val_precision'], label='Precision', linewidth=2,
            color='green', linestyle='--')
    ax.plot(epochs, history['val_recall'], label='Recall', linewidth=2,
            color='orange', linestyle='--')
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('Validation Metrics', fontweight='bold', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 子图4: AUC
    ax = axes[1, 1]
    ax.plot(epochs, history['val_auc'], label='AUC', linewidth=2.5, color='purple')
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('AUC', fontweight='bold')
    ax.set_title('Validation AUC', fontweight='bold', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle('Figure 3B: Complete Training Curves',
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✅ Figure 3B saved: {os.path.basename(save_path)}")


def generate_figure_3c_attention_evolution(history, save_path):
    """
    Figure 3C: 注意力质量演化
    """
    if 'attention_metrics' not in history or len(history['attention_metrics']) == 0:
        print(f"  ⚠️ 跳过Figure 3C: 缺少注意力指标")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(1, len(history['attention_metrics']) + 1)

    # 提取指标
    avg_entropy = [m['avg_entropy'] for m in history['attention_metrics']]
    max_importance = [m['max_importance'] for m in history['attention_metrics']]
    entropy_loss = [m['entropy_loss'] for m in history['attention_metrics']]
    diversity_loss = [m['diversity_loss'] for m in history['attention_metrics']]

    # 子图1: Attention Entropy
    ax = axes[0, 0]
    ax.plot(epochs, avg_entropy, linewidth=2.5, color='steelblue', label='Attention Entropy')
    if 'target_entropy' in history['attention_metrics'][0]:
        target = history['attention_metrics'][0]['target_entropy']
        ax.axhline(target, color='red', linestyle='--', linewidth=2, label=f'Target={target:.2f}')
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Entropy', fontweight='bold')
    ax.set_title('Attention Entropy Evolution', fontweight='bold', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 子图2: Max Importance
    ax = axes[0, 1]
    ax.plot(epochs, max_importance, linewidth=2.5, color='coral', label='Max Importance')
    ax.axhline(0.5, color='green', linestyle='--', linewidth=2, label='Ideal Range')
    ax.axhline(0.3, color='green', linestyle='--', linewidth=2)
    ax.fill_between(epochs, 0.3, 0.5, alpha=0.2, color='green')
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Max Importance', fontweight='bold')
    ax.set_title('Maximum Slice Importance', fontweight='bold', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 子图3: Loss Components
    ax = axes[1, 0]
    ax.plot(epochs, entropy_loss, linewidth=2, color='blue', label='Entropy Loss')
    ax.plot(epochs, diversity_loss, linewidth=2, color='orange', label='Diversity Loss')
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Loss', fontweight='bold')
    ax.set_title('Attention Loss Components', fontweight='bold', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 子图4: F1 vs Max Importance (相关性)
    ax = axes[1, 1]
    ax.scatter(max_importance, history['val_f1'], s=50, alpha=0.6, c=epochs, cmap='viridis')
    ax.set_xlabel('Max Importance', fontweight='bold')
    ax.set_ylabel('Val F1-Score', fontweight='bold')
    ax.set_title('F1 vs. Attention Concentration', fontweight='bold', fontsize=12)
    ax.grid(True, alpha=0.3)

    # 添加趋势线
    z = np.polyfit(max_importance, history['val_f1'], 2)
    p = np.poly1d(z)
    x_trend = np.linspace(min(max_importance), max(max_importance), 100)
    ax.plot(x_trend, p(x_trend), "r--", linewidth=2, alpha=0.8, label='Trend')
    ax.legend()

    plt.suptitle('Figure 3C: Attention Quality Metrics Evolution',
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✅ Figure 3C saved: {os.path.basename(save_path)}")


def generate_figure_4_kan_splines(model, save_path):
    """
    Figure 4: KAN学习的样条函数
    """
    if not hasattr(model, 'ka_classifier'):
        print(f"  ⚠️ 跳过Figure 4: 模型没有KAN分类器")
        return

    try:
        kan = model.ka_classifier
        spline_coeffs = kan.spline_coeffs.detach().cpu().numpy()
        spline_basis = kan.spline_basis.detach().cpu().numpy()
        num_features, num_basis, num_classes = spline_coeffs.shape
    except Exception as e:
        print(f"  ⚠️ 跳过Figure 4: 无法提取KAN参数 ({e})")
        return

    # 选择最有区分度的10个特征
    class_diff = np.abs(spline_coeffs[:, :, 0] - spline_coeffs[:, :, 1]).sum(axis=1)
    top_10 = np.argsort(class_diff)[-10:]

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 5, figure=fig, hspace=0.35, wspace=0.35)

    x_range = np.linspace(-2, 2, 100)

    for idx, feat_idx in enumerate(top_10):
        ax = fig.add_subplot(gs[idx // 5, idx % 5])

        for class_idx, color, label in [(0, 'coral', 'Yang'), (1, 'steelblue', 'Ying')]:
            coeffs = spline_coeffs[feat_idx, :, class_idx]
            basis_centers = spline_basis[feat_idx, :]

            y_values = []
            for x in x_range:
                # RBF近似B-spline
                basis_vals = np.exp(-((x - basis_centers) ** 2) / 0.5)
                y = np.sum(coeffs * basis_vals)
                y_values.append(y)

            ax.plot(x_range, y_values, linewidth=2.5, label=label, color=color)

        ax.set_xlabel('Input', fontsize=10, fontweight='bold')
        ax.set_ylabel('Output', fontsize=10, fontweight='bold')
        ax.set_title(f'Feature {feat_idx+1} (Discriminativeness: {class_diff[feat_idx]:.2f})',
                    fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=9, loc='best')

        # 标记极值点
        y_vals = [np.sum(coeffs * np.exp(-((x - basis_centers) ** 2) / 0.5))
                 for x in x_range]
        y_diff = np.diff(y_vals)
        extrema = np.where(np.diff(np.sign(y_diff)))[0]
        if len(extrema) > 0:
            for ext_idx in extrema[:2]:
                ax.axvline(x_range[ext_idx], color='gray', linestyle=':',
                          alpha=0.5, linewidth=1.5)

    fig.suptitle('Figure 4: KAN Learned Spline Functions (Top-10 Discriminative Features)\n'
                'Solid lines show class-specific non-linear transformations',
                fontsize=14, fontweight='bold', y=0.98)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✅ Figure 4 saved: {os.path.basename(save_path)}")
