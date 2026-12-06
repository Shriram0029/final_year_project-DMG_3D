"""
Model A: standard dense 3D-CNN baseline (3D-ResNet18-style backbone).

This is the reference model: every voxel is convolved densely, every
forward pass, with no gating/skipping of any kind. Used to measure the
"before" numbers (FLOPs, latency, VRAM, accuracy) that DMG-3D is compared
against.
"""

import torch
import torch.nn as nn


class BasicBlock3D(nn.Module):
    """Two 3x3x3 conv layers + residual connection, à la ResNet BasicBlock,
    extended to 3D (Tran et al., 'A Closer Look at Spatiotemporal
    Convolutions for Action Recognition', CVPR 2018)."""

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3,
                                stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3,
                                stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet3DBaseline(nn.Module):
    """
    Compact 3D-ResNet18-style network:
      stem -> 3 ConvBlocks (matching the 3-block structure named in the
      DMG-3D spec) -> global pool -> classifier.

    channels/layers are deliberately modest (this is a final-year-project
    scale model, not a from-scratch Kinetics-pretraining exercise) but the
    block structure mirrors standard 3D-ResNet design.
    """

    def __init__(self, num_classes=4, in_channels=3, base_channels=32):
        super().__init__()
        c = base_channels
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, c, kernel_size=(3, 7, 7),
                      stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
            nn.BatchNorm3d(c),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

        # ConvBlock 1 / 2 / 3 -- named to match the DMG-3D spec's pyramid gating targets
        self.convblock1 = BasicBlock3D(c, c * 2, stride=2)
        self.convblock2 = BasicBlock3D(c * 2, c * 4, stride=2)
        self.convblock3 = BasicBlock3D(c * 4, c * 8, stride=2)

        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Linear(c * 8, num_classes)

    def forward(self, x):
        # x: [B, C, T, H, W]
        x = self.stem(x)
        x = self.convblock1(x)
        x = self.convblock2(x)
        x = self.convblock3(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


if __name__ == "__main__":
    model = ResNet3DBaseline(num_classes=4)
    dummy = torch.randn(2, 3, 16, 112, 112)  # B,C,T,H,W
    out = model(dummy)
    print("Baseline output shape:", out.shape)  # expect [2, 4]
