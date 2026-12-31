"""Backbone factories and feature-dimension discovery."""

import torch
import torch.nn as nn
from torchvision import models

from .network import EnhancedSliceAggregationModel


def _get_timm():
    try:
        import timm
    except ImportError as error:
        raise ImportError("This backbone requires the optional timm dependency") from error
    return timm


def get_model_feature_dim(base_model, input_size=224, model_type='resnet50'):
    """动态获取模型的特征维度"""
    device = next(base_model.parameters()).device
    with torch.no_grad():
        test_input = torch.randn(1, 3, input_size, input_size).to(device)
        features = base_model(test_input)

        if 'swin' in model_type:
            if hasattr(features, 'logits'):
                features = features.logits
            if features.dim() == 3:
                features = torch.mean(features, dim=1)
        else:
            if hasattr(features, 'logits'):
                features = features.logits
            elif isinstance(features, tuple):
                features = features[0]
            if features.dim() == 4:
                features = torch.mean(features, dim=[2, 3])

        if features.dim() > 2:
            features = features.view(features.size(0), -1)

        return features.size(1)


def build_enhanced_model(model_type='resnet50', num_slices=7, aggregation_type='hdmil',
                         use_auxiliary=True, classifier_type=None,
                         pooling_type='mean', use_window_calibration=False,
                         use_window_residual_adapter=False,
                         use_cross_window_interaction=False,
                         encoder_checkpoint=None,
                         public_residual_checkpoint=None, use_position=False):
    """构建改进的模型"""
    if 'swin' in model_type.lower():
        input_size = 224
    else:
        input_size = 299 if model_type == 'inception_v3' else 224

    if model_type == 'resnet50':
        if encoder_checkpoint is not None and public_residual_checkpoint is not None:
            raise ValueError("Choose either public replacement or public residual checkpoint")
        if public_residual_checkpoint is not None:
            from .public_encoder import build_public_domain_residual_resnet50
            base_model, _ = build_public_domain_residual_resnet50(
                public_residual_checkpoint,
            )
        else:
            weights = None if encoder_checkpoint is not None else models.ResNet50_Weights.IMAGENET1K_V1
            base_model = models.resnet50(weights=weights)
            base_model.fc = nn.Identity()

            for param in base_model.parameters():
                param.requires_grad = False
            for param in base_model.layer4.parameters():
                param.requires_grad = True

    elif 'swin' in model_type.lower():
        base_model = _get_timm().create_model('swin_small_patch4_window7_224', pretrained=True, num_classes=0)

        for param in base_model.parameters():
            param.requires_grad = False
        for name, param in base_model.named_parameters():
            if 'layers.2' in name or 'layers.3' in name or 'norm' in name:
                param.requires_grad = True

        print("使用Swin Small模型，解冻最后两层")

    elif model_type == 'resnet101':
        base_model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
        base_model.fc = nn.Identity()

        for param in base_model.parameters():
            param.requires_grad = False
        for param in base_model.layer4.parameters():
            param.requires_grad = True

    elif model_type == 'densenet121':
        base_model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        base_model.classifier = nn.Identity()

        for param in base_model.parameters():
            param.requires_grad = False
        for param in base_model.features.denseblock4.parameters():
            param.requires_grad = True

    elif model_type == 'vgg16':
        base_model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        base_model.classifier = base_model.classifier[:-1]

        for param in base_model.parameters():
            param.requires_grad = False
        for param in base_model.features[24:].parameters():
            param.requires_grad = True
        for param in base_model.classifier.parameters():
            param.requires_grad = True

    elif model_type == 'mobilenet_v2':
        base_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        base_model.classifier = nn.Identity()

        for param in base_model.parameters():
            param.requires_grad = False
        for param in base_model.features[16:].parameters():
            param.requires_grad = True

    elif model_type == 'inception_v3':
        base_model = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)
        base_model.fc = nn.Identity()
        base_model.AuxLogits = None

        for param in base_model.parameters():
            param.requires_grad = False
        for param in base_model.Mixed_7a.parameters():
            param.requires_grad = True
        for param in base_model.Mixed_7b.parameters():
            param.requires_grad = True
        for param in base_model.Mixed_7c.parameters():
            param.requires_grad = True

    elif model_type == 'squeezenet':
        base_model = models.squeezenet1_1(weights=models.SqueezeNet1_1_Weights.IMAGENET1K_V1)
        base_model.classifier = nn.AdaptiveAvgPool2d((1, 1))

        for param in base_model.parameters():
            param.requires_grad = False
        for param in base_model.features[10:].parameters():
            param.requires_grad = True

    elif model_type == 'efficientnet':
        base_model = _get_timm().create_model('efficientnet_b3', pretrained=True)
        base_model.classifier = nn.Identity()

        for param in base_model.parameters():
            param.requires_grad = False
        for param in base_model.blocks[5:].parameters():
            param.requires_grad = True
        for param in base_model.conv_head.parameters():
            param.requires_grad = True
        for param in base_model.bn2.parameters():
            param.requires_grad = True

    elif model_type == 'vit':
        base_model = _get_timm().create_model('vit_base_patch16_224', pretrained=True)
        base_model.head = nn.Identity()

        for param in base_model.parameters():
            param.requires_grad = False
        for name, param in list(base_model.named_parameters())[-30:]:
            param.requires_grad = True

    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    if encoder_checkpoint is not None:
        if model_type != "resnet50":
            raise ValueError("Public infection encoder checkpoint requires resnet50")
        from .public_encoder import load_public_encoder_checkpoint

        load_public_encoder_checkpoint(base_model, encoder_checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = base_model.to(device)
    num_ftrs = get_model_feature_dim(base_model, input_size, model_type)
    print(f"模型 {model_type} 的特征维度: {num_ftrs}")

    model = EnhancedSliceAggregationModel(
        base_model,
        num_slices=num_slices,
        feature_dim=num_ftrs,
        aggregation_type=aggregation_type,
        model_type=model_type,
        use_auxiliary=use_auxiliary,
        classifier_type=classifier_type,
        pooling_type=pooling_type,
        use_window_calibration=use_window_calibration,
        use_window_residual_adapter=use_window_residual_adapter,
        use_cross_window_interaction=use_cross_window_interaction,
    )
    model.use_position = bool(use_position)

    return model
