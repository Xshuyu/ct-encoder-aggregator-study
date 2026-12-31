"""HDMIL attention and Grad-CAM visualization."""

import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pydicom
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from torchvision import transforms


def dcm_to_rgb_image(dcm_path, input_size=224):
    """将DICOM转换为RGB三窗位融合图像"""
    dicom = pydicom.dcmread(dcm_path)
    image = dicom.pixel_array.astype(np.float32)

    if hasattr(dicom, 'RescaleSlope') and hasattr(dicom, 'RescaleIntercept'):
        image = image * dicom.RescaleSlope + dicom.RescaleIntercept

    def apply_window(image, center, width):
        low = center - width // 2
        high = center + width // 2
        img = np.clip(image, low, high)
        img = (img - low) / (high - low) * 255.0
        return np.uint8(img)

    # 三窗位：肺窗、纵隔窗、骨窗
    lung = apply_window(image, -600, 1500)
    mediastinal = apply_window(image, 40, 400)
    bone = apply_window(image, 400, 1800)

    # 融合为RGB
    lung_pil = Image.fromarray(lung).convert("L").resize((input_size, input_size))
    mediastinal_pil = Image.fromarray(mediastinal).convert("L").resize((input_size, input_size))
    bone_pil = Image.fromarray(bone).convert("L").resize((input_size, input_size))

    rgb = Image.merge("RGB", (lung_pil, mediastinal_pil, bone_pil))
    return rgb


def visualize_patient_attention(model, image_tensors, save_path='hdmil_attention.png'):
    """
    可视化HDMIL层的切片间注意力权重
    """
    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        batch_size = image_tensors.size(0)
        num_slices = image_tensors.size(1)

        # 展平切片维度
        x_flat = image_tensors.view(-1, *image_tensors.shape[2:])

        # 提取基础特征
        features = model.base_model(x_flat)

        # 处理不同模型的输出格式
        if hasattr(features, 'logits'):
            features = features.logits
        elif isinstance(features, tuple):
            features = features[0]
        if features.dim() == 4:
            features = torch.mean(features, dim=[2, 3])

        features = features.view(batch_size, num_slices, -1)

        # 提取多模态特征
        multimodal_features = model.multimodal_extractor(x_flat)
        multimodal_features = model.multimodal_fusion(multimodal_features)
        multimodal_features = multimodal_features.view(batch_size, num_slices, -1)

        # 拼接特征
        combined = torch.cat([features, multimodal_features], dim=-1)

        # 获取HDMIL注意力权重
        _, attn_weights = model.hdmil_layer(combined)
        # attn_weights shape: [batch_size, num_heads, num_slices, num_slices]

        # 对多头注意力求平均
        attn = attn_weights.mean(dim=1).squeeze(0).cpu().numpy()

    # 归一化注意力矩阵
    attn = np.maximum(attn, 0)
    if attn.max() > 0:
        attn = attn / attn.max()

    # 创建热力图
    plt.figure(figsize=(10, 8))
    ax=sns.heatmap(
        attn,
        cmap='YlOrRd',
        annot=True,
        fmt=".3f",
        cbar=True,
        square=True,
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        linecolor='gray',
        cbar_kws={'label': 'Attention Weight'}
    )
    ax.invert_yaxis()
    plt.title("HDMIL Inter-Slice Attention Matrix", fontsize=14, fontweight='bold')
    plt.xlabel("Target Slice", fontsize=12)
    plt.ylabel("Query Slice", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ HDMIL 注意力热力图已保存: {save_path}")
    print(f"⚙️  注意力矩阵统计: min={attn.min():.4f}, max={attn.max():.4f}, mean={attn.mean():.4f}")

    return attn


class CustomGradCAM:
    """
    自定义Grad-CAM实现，避免版本依赖问题
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # 注册hook
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_cam(self, input_tensor, target_class=None):
        """
        生成Grad-CAM热力图
        """
        self.model.eval()

        # 前向传播
        output = self.model.base_model(input_tensor)

        # 处理输出
        if hasattr(output, 'logits'):
            output = output.logits
        elif isinstance(output, tuple):
            output = output[0]

        # 如果是4D输出，进行全局平均池化
        if output.dim() == 4:
            output = F.adaptive_avg_pool2d(output, 1).squeeze()

        # 确定目标类别
        if target_class is None:
            target_class = output.argmax(dim=-1)

        # 反向传播
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        # 计算权重
        gradients = self.gradients  # [1, C, H, W]
        activations = self.activations  # [1, C, H, W]

        # 全局平均池化得到权重
        weights = torch.mean(gradients, dim=[2, 3], keepdim=True)

        # 加权求和
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        cam = F.relu(cam)  # ReLU

        # 归一化到0-1
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam


def get_target_layer(model, model_type):
    """
    根据模型类型自动选择目标层
    """
    if 'resnet' in model_type.lower():
        return model.base_model.layer4[-1]
    elif 'efficientnet' in model_type.lower():
        return model.base_model.conv_head
    elif 'densenet' in model_type.lower():
        return model.base_model.features.norm5
    elif 'vgg' in model_type.lower():
        return model.base_model.features[-1]
    elif 'swin' in model_type.lower():
        return model.base_model.layers[-1].blocks[-1].norm1
    elif 'inceptionv3' in model_type.lower():
        # 对于InceptionV3，选择 Mixed_7c 层作为目标层
        return model.base_model.Mixed_7c
    else:
        # 尝试找到最后的卷积层
        for m in reversed(list(model.base_model.modules())):
            if isinstance(m, torch.nn.Conv2d):
                return m
        raise ValueError(f"无法为模型类型 {model_type} 找到合适的目标层")


def generate_gradcam_for_slice(model, image_tensor, target_layer, model_type):
    """
    为单个切片生成Grad-CAM热力图
    """
    device = next(model.parameters()).device
    image_tensor = image_tensor.unsqueeze(0).to(device)

    # 创建Grad-CAM对象
    cam_generator = CustomGradCAM(model, target_layer)

    try:
        # 生成CAM
        cam = cam_generator.generate_cam(image_tensor)
        return cam
    except Exception as e:
        print(f"⚠️  生成Grad-CAM失败: {e}")
        # 返回空热力图
        return np.zeros((7, 7))


def overlay_heatmap_on_image(image_np, heatmap, alpha=0.4):
    """
    将热力图叠加到原图上
    """
    # 确保图像是0-1范围
    if image_np.max() > 1:
        image_np = image_np / 255.0

    # 调整热力图大小
    h, w = image_np.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # 应用颜色映射
    heatmap_colored = cv2.applyColorMap(
        (heatmap_resized * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0

    # 叠加
    overlayed = (1 - alpha) * image_np + alpha * heatmap_colored
    overlayed = np.clip(overlayed, 0, 1)

    return (overlayed * 255).astype(np.uint8)


def generate_patient_gradcam(model, rgb_images, model_type='resnet50',
                            save_dir='gradcam_slices', max_slices=50):
    """
    为所有切片生成Grad-CAM热力图
    """
    os.makedirs(save_dir, exist_ok=True)
    device = next(model.parameters()).device
    model.eval()

    # 获取目标层
    try:
        target_layer = get_target_layer(model, model_type)
        print(f"🎯 目标层: {target_layer.__class__.__name__}")
    except Exception as e:
        print(f"❌ 无法确定目标层: {e}")
        return

    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 限制处理数量
    total = min(len(rgb_images), max_slices) if max_slices else len(rgb_images)

    print(f"🔥 开始生成 {total} 张Grad-CAM热力图...")

    for i in tqdm(range(total), desc="生成Grad-CAM"):
        img = rgb_images[i]
        img_np = np.array(img).astype(np.float32) / 255.0

        # 转换为tensor
        input_tensor = transform(img)

        # 生成热力图
        try:
            cam = generate_gradcam_for_slice(model, input_tensor, target_layer, model_type)

            # 叠加到原图
            overlayed = overlay_heatmap_on_image(img_np, cam, alpha=0.5)

            # 保存
            out_path = os.path.join(save_dir, f"slice_{i+1:04d}_gradcam.jpg")
            cv2.imwrite(out_path, cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR))

        except Exception as e:
            print(f"⚠️  切片 {i+1} 失败: {e}")
            continue

    print(f"✅ Grad-CAM热力图已保存到: {save_dir}")

    # 清理
    torch.cuda.empty_cache()


def create_summary_report(patient_dir, attention_matrix, save_dir):
    """
    创建综合分析报告
    """
    patient_id = os.path.basename(os.path.normpath(patient_dir))

    fig = plt.figure(figsize=(16, 10))

    # 1. 注意力权重分布
    plt.subplot(2, 3, 1)
    slice_importance = attention_matrix.mean(axis=1)
    plt.bar(range(len(slice_importance)), slice_importance, color='steelblue', alpha=0.8)
    plt.title('Average Attention per Slice', fontweight='bold')
    plt.xlabel('Slice Index')
    plt.ylabel('Average Attention')
    plt.grid(True, alpha=0.3)

    # 2. 注意力矩阵热力图
    plt.subplot(2, 3, 2)
    im = plt.imshow(attention_matrix, cmap='YlOrRd', aspect='auto')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title('HDMIL Attention Matrix', fontweight='bold')
    plt.xlabel('Target Slice')
    plt.ylabel('Query Slice')

    # 3. 最重要的切片
    plt.subplot(2, 3, 3)
    top_k = min(10, len(slice_importance))
    top_indices = np.argsort(slice_importance)[-top_k:][::-1]
    plt.barh(range(top_k), slice_importance[top_indices], color='coral', alpha=0.8)
    plt.yticks(range(top_k), [f'Slice {i+1}' for i in top_indices])
    plt.xlabel('Attention Score')
    plt.title(f'Top {top_k} Most Important Slices', fontweight='bold')
    plt.gca().invert_yaxis()

    # 4-6. 展示前3个最重要切片的Grad-CAM
    gradcam_dir = os.path.join(save_dir, 'gradcam_slices')
    for idx, slice_idx in enumerate(top_indices[:3], start=4):
        plt.subplot(2, 3, idx)
        gradcam_path = os.path.join(gradcam_dir, f"slice_{slice_idx+1:04d}_gradcam.jpg")
        if os.path.exists(gradcam_path):
            img = cv2.imread(gradcam_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.imshow(img)
            plt.title(f'Slice {slice_idx+1} Grad-CAM\n(Importance: {slice_importance[slice_idx]:.3f})',
                     fontweight='bold')
            plt.axis('off')
        else:
            plt.text(0.5, 0.5, 'Image Not Found', ha='center', va='center')
            plt.axis('off')

    plt.suptitle(f'Patient {patient_id} - Interpretability Analysis',
                fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()

    report_path = os.path.join(save_dir, 'summary_report.png')
    plt.savefig(report_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"📊 综合报告已保存: {report_path}")


def visualize_patient_folder(model, patient_dir, model_type='resnet50',
                            save_root='visualizations', num_slices=15):
    """
    完整的病人文件夹可视化流程

    参数:
        model: 训练好的模型
        patient_dir: 病人DICOM文件夹路径
        model_type: 模型类型
        save_root: 结果保存根目录
        num_slices: 要抽取的中间切片数量（默认17张，与训练时一致）
    """
    os.makedirs(save_root, exist_ok=True)
    patient_id = os.path.basename(os.path.normpath(patient_dir))
    out_dir = os.path.join(save_root, patient_id)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"🩻 开始处理病人: {patient_id}")
    print(f"{'='*60}")

    # 1. 加载所有DICOM文件并排序
    dcm_files = sorted([
        os.path.join(patient_dir, f)
        for f in os.listdir(patient_dir)
        if f.endswith('.dcm')
    ])
    total_slices = len(dcm_files)
    print(f"📁 检测到 {total_slices} 个DICOM序列")

    # 2. 抽取中间的若干张切片（与训练时逻辑一致）
    if total_slices < num_slices:
        print(f"⚠️  警告: 切片数量不足 {num_slices}，仅有 {total_slices} 张")
        selected_files = dcm_files
        num_slices = total_slices
    else:
        # 选择中间部分的切片
        mid = total_slices // 2
        start = max(0, mid - num_slices // 2)
        end = start + num_slices
        selected_files = dcm_files[start:end]
        print(f"🎯 从第 {start+1} 到第 {end} 张，共抽取 {num_slices} 张中间切片")

    # 打印选择的切片文件名
    print(f"📋 选择的切片:")
    for i, f in enumerate(selected_files, 1):
        print(f"   {i}. {os.path.basename(f)}")

    # 3. 转换为RGB图像
    print("\n🎨 转换DICOM为RGB图像...")
    rgb_images = [dcm_to_rgb_image(p) for p in tqdm(selected_files, desc="转换图像")]
    #gray_images = [dcm_to_grayscale_image(p) for p in tqdm(selected_files, desc="转换为灰度图像")]

    # 3. 准备模型输入
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    tensor_slices = torch.stack([transform(img) for img in rgb_images])
    tensor_slices = tensor_slices.unsqueeze(0).to(next(model.parameters()).device)

    # 4. 生成HDMIL注意力可视化
    print("\n🧠 生成HDMIL注意力可视化...")
    attention_matrix = visualize_patient_attention(
        model,
        tensor_slices,
        save_path=os.path.join(out_dir, "hdmil_attention.png")
    )

    # 5. 生成Grad-CAM热力图
    print("\n🔥 生成Grad-CAM热力图...")
    generate_patient_gradcam(
        model,
        rgb_images,
        model_type=model_type,
        save_dir=os.path.join(out_dir, "gradcam_slices"),
        max_slices=len(rgb_images)  # 处理所有选中的切片
    )

    # 6. 生成综合报告
    print("\n📊 生成综合分析报告...")
    create_summary_report(patient_dir, attention_matrix, out_dir)

    print(f"\n{'='*60}")
    print(f"✅ 病人 {patient_id} 可视化完成")
    print(f"📁 结果保存在: {out_dir}")
    print(f"📊 处理的切片数: {num_slices}")
    print(f"{'='*60}\n")

    return out_dir
