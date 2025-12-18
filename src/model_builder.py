import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from efficientnet_pytorch import EfficientNet
from torchsummary import summary

from config import config

class ChannelAttention(nn.Module):
    """Channel Attention Module"""
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        b, c, _, _ = x.size()
        
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        
        out = avg_out + max_out
        out = self.sigmoid(out).view(b, c, 1, 1)
        
        return x * out.expand_as(x)

class SpatialAttention(nn.Module):
    """Spatial Attention Module"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        
        return x * self.sigmoid(out)

class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, in_channels, reduction_ratio=16):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention()
    
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

class AutismClassifier(nn.Module):
    """Main classification model with attention mechanisms"""
    def __init__(self, base_model_name='efficientnet-b3', num_classes=2, pretrained=True):
        super(AutismClassifier, self).__init__()
        
        self.base_model_name = base_model_name
        
        # Load pretrained base model
        if 'efficientnet' in base_model_name.lower():
            if pretrained:
                self.base_model = EfficientNet.from_pretrained(base_model_name)
            else:
                self.base_model = EfficientNet.from_name(base_model_name)
            in_features = self.base_model._fc.in_features
            self.base_model._fc = nn.Identity()
            
        elif 'resnet' in base_model_name.lower():
            if '50' in base_model_name:
                self.base_model = models.resnet50(pretrained=pretrained)
            elif '101' in base_model_name:
                self.base_model = models.resnet101(pretrained=pretrained)
            else:
                self.base_model = models.resnet34(pretrained=pretrained)
            in_features = self.base_model.fc.in_features
            self.base_model.fc = nn.Identity()
            
        elif 'convnext' in base_model_name.lower():
            if 'small' in base_model_name:
                self.base_model = models.convnext_small(pretrained=pretrained)
            elif 'base' in base_model_name:
                self.base_model = models.convnext_base(pretrained=pretrained)
            elif 'large' in base_model_name:
                self.base_model = models.convnext_large(pretrained=pretrained)
            else:
                self.base_model = models.convnext_tiny(pretrained=pretrained)
            in_features = self.base_model.classifier[2].in_features
            self.base_model.classifier[2] = nn.Identity()
            
        elif 'densenet' in base_model_name.lower():
            self.base_model = models.densenet121(pretrained=pretrained)
            in_features = self.base_model.classifier.in_features
            self.base_model.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Model {base_model_name} not supported")
        
        # Freeze early layers
        self._freeze_layers()
        
        # Attention mechanism
        self.attention = CBAM(in_features)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(config.DROPOUT_RATE),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(config.DROPOUT_RATE / 2),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(config.DROPOUT_RATE / 4),
            
            nn.Linear(128, num_classes)
        )
        
        # Feature normalization
        self.feature_norm = nn.LayerNorm(in_features)
        
        # Initialize weights
        self._initialize_weights()
    
    def _freeze_layers(self):
        """Freeze early layers of the base model"""
        # Freeze all layers initially
        for param in self.base_model.parameters():
            param.requires_grad = False
        
        # Unfreeze later layers based on model type
        if 'efficientnet' in self.base_model_name:
            # Unfreeze last 15 blocks
            for param in self.base_model._blocks[-15:].parameters():
                param.requires_grad = True
            # Unfreeze final layers
            for param in self.base_model._conv_head.parameters():
                param.requires_grad = True
            for param in self.base_model._bn1.parameters():
                param.requires_grad = True
            
        elif 'resnet' in self.base_model_name:
            # Unfreeze layer4 and fc
            for param in self.base_model.layer4.parameters():
                param.requires_grad = True
            
        elif 'convnext' in self.base_model_name:
            # Unfreeze last stages
            for param in self.base_model.features[-3:].parameters():
                param.requires_grad = True
    
    def _initialize_weights(self):
        """Initialize classifier weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Extract features from base model
        features = self.base_model(x)
        
        # Reshape if needed (for 4D features from some models)
        if features.dim() == 4:
            # Apply attention
            features = self.attention(features)
            # Global average pooling
            features = F.adaptive_avg_pool2d(features, 1)
            features = features.view(features.size(0), -1)
        
        # Normalize features
        features = self.feature_norm(features)
        
        # Classification
        logits = self.classifier(features)
        
        return {
            'logits': logits,
            'features': features
        }

def create_model(model_name=None, num_classes=None, pretrained=None):
    """Factory function to create model"""
    if model_name is None:
        model_name = config.MODEL_NAME
    if num_classes is None:
        num_classes = config.NUM_CLASSES
    if pretrained is None:
        pretrained = config.PRETRAINED
    
    print(f"🔄 Creating model: {model_name}")
    print(f"   - Pretrained: {pretrained}")
    print(f"   - Classes: {num_classes}")
    
    model = AutismClassifier(
        base_model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained
    )
    
    # Move to device
    model = model.to(config.DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"📊 Model Info:")
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    print(f"   - Device: {config.DEVICE}")
    
    return model

def print_model_summary(model):
    """Print model architecture summary"""
    input_size = (3, *config.IMAGE_SIZE)
    try:
        summary(model, input_size, device=str(config.DEVICE).split(':')[0])
    except:
        print("⚠️  Could not generate model summary")
        
        # Manual parameter count
        print("\nModel Layers:")
        for name, module in model.named_children():
            num_params = sum(p.numel() for p in module.parameters())
            trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            print(f"  {name:20} Parameters: {num_params:,} (Trainable: {trainable_params:,})")