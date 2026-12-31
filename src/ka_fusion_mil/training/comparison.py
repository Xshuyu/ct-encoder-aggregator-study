"""Multi-backbone experiment orchestration and reporting."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .improved import train_improved_model


def compare_models(model_types=['resnet50', 'efficientnet', 'swin'],
                  data_root='data', epochs=50, slices_per_patient=7,
                  aggregation_type='hdmil', use_cosine_annealing=True,
                  series_policy='largest', dicom_sort='metadata'):
    """
    比较多个模型的性能

    参数:
        model_types: 要比较的模型类型列表
        data_root: 数据根目录
        epochs: 训练轮数
        slices_per_patient: 每个病人的切片数
        aggregation_type: 聚合方法
        use_cosine_annealing: 是否使用余弦退火

    返回:
        comparison_results: 包含所有模型性能比较结果的字典
    """
    print("="*60)
    print("开始模型比较")
    print("="*60)

    # 存储所有模型的结果
    all_results = {}

    for model_type in model_types:
        print(f"\n开始训练 {model_type} 模型")
        print("-"*40)

        try:
            # 训练模型
            # model, history, test_metrics = train_enhanced_model(
            #     data_root=data_root,
            #     epochs=epochs,
            #     slices_per_patient=slices_per_patient,
            #     model_type=model_type,
            #     aggregation_type=aggregation_type,
            #     use_cosine_annealing=use_cosine_annealing
            # )

            # 训练模型
            model, history, test_metrics = train_improved_model(
                data_root=data_root,
                epochs=epochs,
                slices_per_patient=slices_per_patient,
                model_type=model_type,
                aggregation_type=aggregation_type,
                use_cosine_annealing=use_cosine_annealing,
                series_policy=series_policy,
                dicom_sort=dicom_sort,
            )


            # 存储结果
            all_results[model_type] = {
                'test_metrics': test_metrics,
                'history': history
            }

            print(f"{model_type} 模型训练完成")

        except Exception as e:
            print(f"训练 {model_type} 模型时出错: {e}")
            continue

    # 生成比较报告
    generate_comparison_report(all_results)

    return all_results


def generate_comparison_report(all_results):
    """
    生成模型比较报告和可视化图表

    参数:
        all_results: 包含所有模型结果的字典
    """
    print("\n" + "="*60)
    print("模型比较报告")
    print("="*60)

    # 创建比较表格
    comparison_df = pd.DataFrame()

    for model_name, results in all_results.items():
        metrics = results['test_metrics']
        row = {
            'Model': model_name,
            'Accuracy': metrics['Accuracy'],
            'Precision': metrics['Precision'],
            'Recall': metrics['Recall'],
            'F1 Score': metrics['F1 Score'],
            'AUC': metrics['AUC'],
            'PR AUC': metrics['PR AUC']
        }
        comparison_df = comparison_df.append(row, ignore_index=True)

    # 设置模型名为索引
    comparison_df.set_index('Model', inplace=True)

    # 打印比较表格
    print("\n模型性能比较 (测试集):")
    print("-"*80)
    print(comparison_df.round(4))

    # 保存比较结果到CSV
    comparison_df.to_csv('model_comparison_results.csv')
    print("\n比较结果已保存到 'model_comparison_results.csv'")

    # 创建可视化图表
    plt.figure(figsize=(15, 10))

    # 1. 指标对比柱状图
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC', 'PR AUC']

    for i, metric in enumerate(metrics_to_plot, 1):
        plt.subplot(2, 3, i)
        comparison_df[metric].plot(kind='bar', color='skyblue')
        plt.title(f'{metric} Comparison')
        plt.ylabel(metric)
        plt.xticks(rotation=45)
        plt.ylim(0.5, 1.0)  # 设置统一的y轴范围以便比较

    plt.tight_layout()
    plt.savefig('model_comparison_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. 训练过程对比图
    plt.figure(figsize=(15, 5))

    # 训练损失对比
    plt.subplot(1, 3, 1)
    for model_name, results in all_results.items():
        plt.plot(results['history']['train_loss'], label=model_name)
    plt.title('Training Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    # 验证准确率对比
    plt.subplot(1, 3, 2)
    for model_name, results in all_results.items():
        plt.plot(results['history']['val_acc'], label=model_name)
    plt.title('Validation Accuracy Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # 验证F1分数对比
    plt.subplot(1, 3, 3)
    for model_name, results in all_results.items():
        plt.plot(results['history']['val_f1'], label=model_name)
    plt.title('Validation F1 Score Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.legend()

    plt.tight_layout()
    plt.savefig('model_comparison_training.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. 雷达图对比
    plt.figure(figsize=(10, 10))
    ax = plt.subplot(111, polar=True)

    # 准备雷达图数据
    categories = list(metrics_to_plot)
    N = len(categories)

    # 计算每个角度的值
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # 闭合雷达图

    # 绘制每个模型的雷达图
    for model_name, results in all_results.items():
        values = [results['test_metrics'][metric] for metric in categories]
        values += values[:1]  # 闭合雷达图

        ax.plot(angles, values, linewidth=2, label=model_name)
        ax.fill(angles, values, alpha=0.1)

    # 添加类别标签
    plt.xticks(angles[:-1], categories)

    # 添加图例
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))

    plt.title('Model Performance Radar Chart', size=15, y=1.05)
    plt.savefig('model_comparison_radar.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("\n比较图表已保存:")
    print("- model_comparison_metrics.png: 各指标柱状图对比")
    print("- model_comparison_training.png: 训练过程对比")
    print("- model_comparison_radar.png: 性能雷达图对比")

    # 找出最佳模型
    best_model = comparison_df['F1 Score'].idxmax()
    best_f1 = comparison_df['F1 Score'].max()

    print(f"\n最佳模型: {best_model} (F1 Score: {best_f1:.4f})")

    return comparison_df
