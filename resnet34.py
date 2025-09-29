import torch
import torch.nn as nn
import torch.nn.functional as F
from torchinfo import summary


class ResidualBlock(nn.Module):
    """
    ResNet BasicBlock WITH residual connection.
    This is the standard ResNet block with skip connection.
    """

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()

        # First convolutional layer
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        # Second convolutional layer
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Downsample layer for dimension matching (if needed)
        self.downsample = downsample

    def forward(self, x):
        # Store input for residual connection
        identity = x

        # First conv + bn + relu
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        # Second conv + bn (NO RELU YET!)
        out = self.conv2(out)
        out = self.bn2(out)

        # Apply downsample to identity if needed (for dimension matching)
        if self.downsample is not None:
            identity = self.downsample(identity)

        # RESIDUAL CONNECTION - This is the KEY difference from Plain network!
        out += identity  # Add skip connection

        # Apply ReLU after adding residual
        out = F.relu(out)

        return out


class ResNet34(nn.Module):
    """
    ResNet-34 Network: ResNet-34 architecture WITH residual connections.

    Architecture identical to Plain-34 but WITH skip connections:
    - Initial conv layer (7x7, stride=2)
    - MaxPool (3x3, stride=2)
    - 4 stages of Residual blocks:
      - Stage 1: 3 blocks, 64 channels
      - Stage 2: 4 blocks, 128 channels, stride=2 for first block
      - Stage 3: 6 blocks, 256 channels, stride=2 for first block
      - Stage 4: 3 blocks, 512 channels, stride=2 for first block
    - Global Average Pool
    - Fully Connected layer
    """

    def __init__(self, num_classes=5):
        super(ResNet34, self).__init__()

        # Initial convolutional layer (IDENTICAL to Plain-34)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Residual block stages (SAME structure as Plain-34 but WITH residual connections)
        self.stage1 = self._make_stage(64, 64, 3, stride=1)  # 3 blocks, 64 channels
        self.stage2 = self._make_stage(64, 128, 4, stride=2)  # 4 blocks, 128 channels
        self.stage3 = self._make_stage(128, 256, 6, stride=2)  # 6 blocks, 256 channels
        self.stage4 = self._make_stage(256, 512, 3, stride=2)  # 3 blocks, 512 channels

        # Final layers (IDENTICAL to Plain-34)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

        # Initialize weights (IDENTICAL to Plain-34)
        self._initialize_weights()

    def _make_stage(self, in_channels, out_channels, num_blocks, stride):
        """
        Create a stage consisting of multiple ResidualBlocks.

        Args:
            in_channels: Input channels for the first block
            out_channels: Output channels for all blocks in this stage
            num_blocks: Number of blocks in this stage
            stride: Stride for the first block (usually 1 or 2)
        """
        downsample = None

        # If we need to change dimensions or stride, create downsample layer
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )

        layers = []

        # First block (may have stride=2 and different input/output channels)
        layers.append(ResidualBlock(in_channels, out_channels, stride, downsample))

        # Remaining blocks (stride=1, same input/output channels)
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """Initialize model weights using He initialization (IDENTICAL to Plain-34)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Initial conv + bn + relu + maxpool (IDENTICAL to Plain-34)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool(x)

        # Residual block stages (SAME flow as Plain-34 but WITH skip connections)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        # Final classification layers (IDENTICAL to Plain-34)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


def create_resnet34(num_classes=5):
    """
    Factory function to create ResNet-34 model.

    Args:
        num_classes: Number of output classes (default: 5 for Indonesian food dataset)

    Returns:
        ResNet34 model instance
    """
    return ResNet34(num_classes=num_classes)


def test_model():
    """
    Test function to verify the ResNet-34 model works correctly.
    This function creates a model and prints its architecture summary.
    """
    print("Creating ResNet-34 model...")
    model = create_resnet34(num_classes=5)

    # Print model summary
    print("\\n" + "=" * 50)
    print("RESNET-34 MODEL ARCHITECTURE SUMMARY")
    print("=" * 50)

    # Test with typical input size for image classification (224x224)
    try:
        summary(model, input_size=(1, 3, 224, 224), verbose=1)
    except Exception as e:
        print(f"Error in torchinfo summary: {e}")
        print("Trying manual forward pass...")

        # Manual test
        model.eval()
        with torch.no_grad():
            test_input = torch.randn(1, 3, 224, 224)
            output = model(test_input)
            print(f"Input shape: {test_input.shape}")
            print(f"Output shape: {output.shape}")
            print(f"Expected output shape: (1, 5)")
            print(f"Model works correctly: {output.shape == (1, 5)}")

    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    return model


def compare_architectures():
    """
    Compare Plain-34 vs ResNet-34 architectures side by side
    """
    print("\\n" + "=" * 80)
    print("ARCHITECTURE COMPARISON: PLAIN-34 vs RESNET-34")
    print("=" * 80)

    # Import Plain-34 for comparison
    try:
        from plain34 import create_plain34

        plain_model = create_plain34(num_classes=5)
        resnet_model = create_resnet34(num_classes=5)

        plain_params = sum(p.numel() for p in plain_model.parameters())
        resnet_params = sum(p.numel() for p in resnet_model.parameters())

        print(f"Plain-34 Parameters:  {plain_params:,}")
        print(f"ResNet-34 Parameters: {resnet_params:,}")
        print(f"Parameter Difference: {resnet_params - plain_params:,}")

        # Both should have identical parameter counts since only difference is skip connections
        if plain_params == resnet_params:
            print(
                "✅ IDENTICAL parameter count - difference is only in skip connections!"
            )
        else:
            print("⚠️ Parameter count differs - check implementation")

        print("\\nKey Differences:")
        print("📋 Plain-34:  out = F.relu(conv2(conv1(x)))")
        print("📋 ResNet-34: out = F.relu(conv2(conv1(x)) + x)  ← Skip connection!")

    except ImportError:
        print("⚠️ Could not import Plain-34 for comparison")

    print("=" * 80)


if __name__ == "__main__":
    # Test the ResNet-34 model when running this file directly
    model = test_model()

    # Compare with Plain-34 if available
    compare_architectures()

    print("\\n" + "=" * 50)
    print("RESNET-34 MODEL READY FOR TRAINING!")
    print("=" * 50)
    print("Key Features:")
    print("✅ Residual connections (skip connections)")
    print("✅ Identical architecture to Plain-34 except for skip connections")
    print("✅ Should solve degradation problem")
    print("✅ Ready for fair comparison with Plain-34")
    print("\\nNext steps:")
    print("1. Use identical hyperparameters as Plain-34 training")
    print("2. Train on same dataset split")
    print("3. Compare results to analyze residual connection impact")
