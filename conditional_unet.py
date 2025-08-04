import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DoubleConv(nn.Module):
    """Double convolution block used in UNet"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class ColorEmbedding(nn.Module):
    """Embedding layer for color conditioning"""
    def __init__(self, num_colors, embed_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(num_colors, embed_dim)
        self.embed_dim = embed_dim

    def forward(self, color_idx):
        return self.embedding(color_idx)

class FiLM(nn.Module):
    """Feature-wise Linear Modulation for conditioning"""
    def __init__(self, condition_dim, feature_dim):
        super().__init__()
        self.gamma_layer = nn.Linear(condition_dim, feature_dim)
        self.beta_layer = nn.Linear(condition_dim, feature_dim)

    def forward(self, feature_map, condition):
        # feature_map: (B, C, H, W)
        # condition: (B, condition_dim)
        gamma = self.gamma_layer(condition).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = self.beta_layer(condition).unsqueeze(-1).unsqueeze(-1)    # (B, C, 1, 1)

        return gamma * feature_map + beta

class ConditionalUNet(nn.Module):
    """UNet with color conditioning using FiLM layers"""
    def __init__(self, n_channels=1, n_classes=3, num_colors=10, bilinear=False):
        super(ConditionalUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        # Color embedding
        self.color_embedding = ColorEmbedding(num_colors, embed_dim=128)

        # UNet encoder
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # FiLM conditioning layers for encoder
        self.film1 = FiLM(128, 64)
        self.film2 = FiLM(128, 128)
        self.film3 = FiLM(128, 256)
        self.film4 = FiLM(128, 512)
        self.film5 = FiLM(128, 1024 // factor)

        # UNet decoder
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

        # FiLM conditioning layers for decoder
        self.film_up1 = FiLM(128, 512 // factor)
        self.film_up2 = FiLM(128, 256 // factor)
        self.film_up3 = FiLM(128, 128 // factor)
        self.film_up4 = FiLM(128, 64)

    def forward(self, x, color_idx):
        # Get color embedding
        color_embed = self.color_embedding(color_idx)  # (B, 128)

        # Encoder with FiLM conditioning
        x1 = self.inc(x)
        x1 = self.film1(x1, color_embed)

        x2 = self.down1(x1)
        x2 = self.film2(x2, color_embed)

        x3 = self.down2(x2)
        x3 = self.film3(x3, color_embed)

        x4 = self.down3(x3)
        x4 = self.film4(x4, color_embed)

        x5 = self.down4(x4)
        x5 = self.film5(x5, color_embed)

        # Decoder with FiLM conditioning
        x = self.up1(x5, x4)
        x = self.film_up1(x, color_embed)

        x = self.up2(x, x3)
        x = self.film_up2(x, color_embed)

        x = self.up3(x, x2)
        x = self.film_up3(x, color_embed)

        x = self.up4(x, x1)
        x = self.film_up4(x, color_embed)

        logits = self.outc(x)
        return torch.sigmoid(logits)  # For RGB output in [0,1]

# Expanded color mapping to include all colors found in your dataset
COLOR_MAP = {
    'red': 0,
    'blue': 1,
    'green': 2,
    'yellow': 3,
    'purple': 4,
    'orange': 5,
    'pink': 6,
    'brown': 7,
    'black': 8,
    'white': 9,
    'cyan': 10,
    'magenta': 11,
    'gray': 12,
    'grey': 12,  # Same as gray
    'lime': 13,
    'navy': 14,
    'maroon': 15,
    'olive': 16,
    'teal': 17,
    'silver': 18,
    'gold': 19
}

def get_color_index(color_name):
    """Convert color name to index"""
    color_lower = color_name.lower()
    if color_lower in COLOR_MAP:
        return COLOR_MAP[color_lower]
    else:
        print(f"Warning: Unknown color '{color_name}', using red (index 0)")
        return 0  # Default to red

# Model initialization function
def create_model(num_colors=len(COLOR_MAP)):
    """Create and return the conditional UNet model"""
    model = ConditionalUNet(
        n_channels=1,      # Grayscale input
        n_classes=3,       # RGB output
        num_colors=num_colors,
        bilinear=True
    )
    return model

# Test the model
if __name__ == "__main__":
    # Test model creation and forward pass
    model = create_model()

    # Create dummy inputs
    batch_size = 4
    img_size = 256
    x = torch.randn(batch_size, 1, img_size, img_size)  # Grayscale polygon images
    color_indices = torch.randint(0, len(COLOR_MAP), (batch_size,))  # Color indices

    # Forward pass
    with torch.no_grad():
        output = model(x, color_indices)
        print(f"Input shape: {x.shape}")
        print(f"Color indices shape: {color_indices.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Number of colors supported: {len(COLOR_MAP)}")
        print(f"Available colors: {list(COLOR_MAP.keys())}")
        print("Model test successful!")
