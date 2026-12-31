"""Latent feature extraction and t-SNE visualization."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.manifold import TSNE


def get_features_with_labels(model, dataloader, device):
    model.eval()
    features = []
    labels = []

    with torch.no_grad():
        for imgs, lbls, _ in dataloader:  # 忽略 patient_id
            imgs = imgs.to(device)
            # 获取特征 - 只使用基础模型部分
            base_model = model.base_model
            batch_size = imgs.size(0)
            num_slices = imgs.size(1)

            # 展平切片维度
            x = imgs.view(-1, *imgs.shape[2:])
            slice_features = base_model(x)

            # 特殊处理Swin Transformer的输出
            if 'swin' in model.model_type:
                if hasattr(slice_features, 'logits'):
                    slice_features = slice_features.logits
                # 对序列特征进行全局平均池化
                if slice_features.dim() == 3:  # 序列特征 (N, L, C)
                    slice_features = torch.mean(slice_features, dim=1)  # 在序列长度上平均
            else:
                # 处理其他模型的输出
                if slice_features.dim() == 4:  # 空间特征图 (N, C, H, W)
                    slice_features = torch.mean(slice_features, dim=[2, 3])  # 全局平均池化

            # 确保特征是2D的
            if slice_features.dim() > 2:
                slice_features = slice_features.view(slice_features.size(0), -1)

            # 恢复切片维度
            slice_features = slice_features.view(batch_size, num_slices, -1)

            # 使用平均池化聚合切片特征
            aggregated = torch.mean(slice_features, dim=1)

            features.append(aggregated.cpu().numpy())
            labels.extend(lbls.numpy())

    features = np.concatenate(features, axis=0)
    labels = np.array(labels)
    return features, labels


def plot_tsne(features, labels, title='t-SNE of Features', save_path='tsne_visualization.png'):
    # 检查并展平数据
    if features.ndim > 2:
        features = features.reshape(features.shape[0], -1)
    # 动态设置perplexity
    n_samples = features.shape[0]
    perplexity = min(30, max(5, n_samples // 3))

    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    reduced = tsne.fit_transform(features)

    plt.figure(figsize=(10, 8))
    palette = sns.color_palette("hls", len(set(labels)))
    sns.scatterplot(x=reduced[:, 0], y=reduced[:, 1], hue=labels, palette=palette, s=60, alpha=0.7)
    plt.title(title)
    plt.legend(title='Class', loc='best')
    plt.savefig(save_path)
    plt.close()
