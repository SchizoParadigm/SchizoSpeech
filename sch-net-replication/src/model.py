"""
Sch-Net: A Deep Learning Architecture for Automatic Detection of Schizophrenia
Implementation based on Fu et al. (2021) - BioMedical Engineering OnLine

Paper specifications:
- Input: 128×256 spectrograms
- Conv layers with skip connections and CBAM attention
- Binary classification (schizophrenia vs. control)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module
    Combines channel and spatial attention mechanisms
    """
    def __init__(self, channels, reduction_ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc1 = nn.Conv2d(channels, channels // reduction_ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(channels // reduction_ratio, channels, 1, bias=False)
        
        # Spatial Attention
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Channel attention
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        channel_att = self.sigmoid(avg_out + max_out)
        x = x * channel_att
        
        # Spatial attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = self.sigmoid(self.conv_spatial(torch.cat([avg_out, max_out], dim=1)))
        x = x * spatial_att
        
        return x


class ConvBlock(nn.Module):
    """
    Standard convolutional block: Conv -> BN -> ReLU
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class SchNet(nn.Module):
    """
    Sch-Net Architecture for Schizophrenic Speech Detection
    
    Architecture details from Table 2:
    - Conv1: 2×[3×3(64 filters)]
    - Conv2: 2×[3×3(128 filters)]
    - Conv3: 2×[3×3(256 filters)]
    - Conv4: 2×[3×3(512 filters)]
    - Conv5-8: 3×3(512 filters) for skip connections
    - Max-pooling: 2×2
    - Average-pooling: 2×2
    - CBAM: 7×7 (2048 filters)
    - FC: 1×1×512, 1×1×2
    """
    def __init__(self, num_classes=2):
        super(SchNet, self).__init__()
        
        # Conv1: 2 layers with 64 filters
        self.conv1_1 = ConvBlock(1, 64)  # Input is single-channel spectrogram
        self.conv1_2 = ConvBlock(64, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # Conv2: 2 layers with 128 filters
        self.conv2_1 = ConvBlock(64, 128)
        self.conv2_2 = ConvBlock(128, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Conv3: 2 layers with 256 filters
        self.conv3_1 = ConvBlock(128, 256)
        self.conv3_2 = ConvBlock(256, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Conv4: 2 layers with 512 filters
        self.conv4_1 = ConvBlock(256, 512)
        self.conv4_2 = ConvBlock(512, 512)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        # Skip connections (3 skip connections with 512 filters each)
        self.skip1_conv = ConvBlock(64, 512)
        self.skip1_pool = nn.AvgPool2d(16, 16)  # Reduce spatial dimensions to match Conv4 output
        
        self.skip2_conv = ConvBlock(128, 512)
        self.skip2_pool = nn.AvgPool2d(8, 8)
        
        self.skip3_conv = ConvBlock(256, 512)
        self.skip3_pool = nn.AvgPool2d(4, 4)
        
        # Concatenation increases channels: 512 (Conv4) + 512*3 (skip connections) = 2048
        # CBAM with 2048 filters, kernel size 7×7
        self.cbam = CBAM(2048, reduction_ratio=16, kernel_size=7)
        
        # Conv layer after CBAM to reduce to 512 channels
        self.conv_after_cbam = ConvBlock(2048, 512)
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Fully connected layers: 512 -> 2
        self.fc1 = nn.Linear(512, 512)
        self.relu_fc = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        # Backbone - Conv1
        x1 = self.conv1_1(x)
        x1 = self.conv1_2(x1)
        skip1 = x1  # Save for skip connection
        x1 = self.pool1(x1)
        
        # Conv2
        x2 = self.conv2_1(x1)
        x2 = self.conv2_2(x2)
        skip2 = x2  # Save for skip connection
        x2 = self.pool2(x2)
        
        # Conv3
        x3 = self.conv3_1(x2)
        x3 = self.conv3_2(x3)
        skip3 = x3  # Save for skip connection
        x3 = self.pool3(x3)
        
        # Conv4
        x4 = self.conv4_1(x3)
        x4 = self.conv4_2(x4)
        x4 = self.pool4(x4)
        
        # Process skip connections
        skip1 = self.skip1_conv(skip1)
        skip1 = self.skip1_pool(skip1)
        
        skip2 = self.skip2_conv(skip2)
        skip2 = self.skip2_pool(skip2)
        
        skip3 = self.skip3_conv(skip3)
        skip3 = self.skip3_pool(skip3)
        
        # Concatenate all features
        x_concat = torch.cat([x4, skip1, skip2, skip3], dim=1)  # 2048 channels
        
        # Apply CBAM
        x_att = self.cbam(x_concat)
        
        # Reduce channels
        x_reduced = self.conv_after_cbam(x_att)
        
        # Global pooling
        x_pooled = self.global_pool(x_reduced)
        x_flat = x_pooled.view(x_pooled.size(0), -1)
        
        # Fully connected layers
        x_fc = self.fc1(x_flat)
        x_fc = self.relu_fc(x_fc)
        x_fc = self.dropout(x_fc)
        output = self.fc2(x_fc)
        
        return output


class SchNetBackbone(nn.Module):
    """Backbone network without skip connections and CBAM (for ablation studies)"""
    def __init__(self, num_classes=2):
        super(SchNetBackbone, self).__init__()
        
        # Conv layers
        self.conv1_1 = ConvBlock(1, 64)
        self.conv1_2 = ConvBlock(64, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2_1 = ConvBlock(64, 128)
        self.conv2_2 = ConvBlock(128, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3_1 = ConvBlock(128, 256)
        self.conv3_2 = ConvBlock(256, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.conv4_1 = ConvBlock(256, 512)
        self.conv4_2 = ConvBlock(512, 512)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        # Global pooling and FC
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(512, 512)
        self.relu_fc = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        x = self.conv1_1(x)
        x = self.conv1_2(x)
        x = self.pool1(x)
        
        x = self.conv2_1(x)
        x = self.conv2_2(x)
        x = self.pool2(x)
        
        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.pool3(x)
        
        x = self.conv4_1(x)
        x = self.conv4_2(x)
        x = self.pool4(x)
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.dropout(x)
        output = self.fc2(x)
        
        return output


if __name__ == "__main__":
    # Test the model
    model = SchNet(num_classes=2)
    print("Sch-Net Architecture:")
    print(model)
    
    # Test with dummy input (batch_size=4, channels=1, height=128, width=256)
    dummy_input = torch.randn(4, 1, 128, 256)
    output = model(dummy_input)
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
