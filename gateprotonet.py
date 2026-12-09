import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================
# 1. HAAR DWT FREQUENCY-AWARE STEM
# =====================================================

class DWTStem(nn.Module):

    def __init__(self, out_channels=64):

        super().__init__()

        filters = torch.tensor([
            [[1, 1], [1, 1]],
            [[-1, -1], [1, 1]],
            [[-1, 1], [-1, 1]],
            [[1, -1], [-1, 1]]
        ], dtype=torch.float32) / 2.0

        self.register_buffer(
            "filters",
            filters.unsqueeze(1).repeat(3, 1, 1, 1)
        )

        self.project = nn.Sequential(
            nn.Conv2d(
                12,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        x = F.conv2d(
            x,
            self.filters,
            stride=2,
            groups=3
        )

        return self.project(x)


# =====================================================
# 2. LOCAL CONVOLUTIONAL FEATURE PATH
# =====================================================

class LocalPath(nn.Module):

    def __init__(self, channels=128):

        super().__init__()

        self.layers = nn.Sequential(

            nn.Conv2d(
                64,
                channels,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.layers(x)


# =====================================================
# 3. GLOBAL FEATURE-LEARNING PATH
# =====================================================

class GlobalPath(nn.Module):

    def __init__(self, channels=128):

        super().__init__()

        self.patch_embed = nn.Sequential(

            nn.Conv2d(
                64,
                channels,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )

        self.blocks = nn.Sequential(
            self.ResMLPBlock(channels),
            self.ResMLPBlock(channels)
        )

    @staticmethod
    def ResMLPBlock(channels):

        return nn.Sequential(

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels
            ),

            nn.GELU(),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=1
            ),

            nn.GELU(),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=1
            )
        )

    def forward(self, x):

        x = self.patch_embed(x)

        return self.blocks(x) + x


# =====================================================
# 4. CROSS-GATED ADAPTIVE FUSION
# =====================================================

class GateFusion(nn.Module):

    def __init__(self, channels=128):

        super().__init__()

        self.local_gate = nn.Conv2d(
            channels,
            channels,
            kernel_size=1
        )

        self.global_gate = nn.Conv2d(
            channels,
            channels,
            kernel_size=1
        )

        self.fusion = nn.Sequential(

            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=1
            ),

            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, local, global_features):

        local_weight = torch.sigmoid(
            self.local_gate(global_features)
        )

        global_weight = torch.sigmoid(
            self.global_gate(local)
        )

        local = local * local_weight

        global_features = (
            global_features * global_weight
        )

        fused_features = self.fusion(
            torch.cat(
                [local, global_features],
                dim=1
            )
        )

        return fused_features


# =====================================================
# 5. PROTOTYPE-BASED EXPLAINABLE CLASSIFICATION
# =====================================================

class PrototypeHead(nn.Module):

    def __init__(
        self,
        channels=128,
        num_classes=7,
        prototypes_per_class=3
    ):

        super().__init__()

        self.num_classes = num_classes

        self.prototypes_per_class = (
            prototypes_per_class
        )

        self.prototypes = nn.Parameter(

            torch.randn(
                num_classes,
                prototypes_per_class,
                channels
            ) * 0.05
        )

        self.temperature = nn.Parameter(
            torch.tensor(1.0)
        )

    def forward(self, features):

        # Global average pooling
        features = F.adaptive_avg_pool2d(
            features,
            1
        ).flatten(1)

        # Normalize feature vectors
        features = F.normalize(
            features,
            dim=1
        )

        # Normalize learnable prototypes
        prototypes = F.normalize(
            self.prototypes,
            dim=2
        )

        # Calculate cosine similarity
        similarities = torch.einsum(
            "bd,cpd->bcp",
            features,
            prototypes
        )

        # Maximum prototype similarity per class
        class_scores = similarities.max(
            dim=2
        ).values

        # Convert similarities into classification logits
        logits = class_scores * (
            10.0 /
            self.temperature.abs().clamp(min=0.1)
        )

        return logits, similarities


# =====================================================
# 6. COMPLETE SEVEN-CLASS GATEPROTONET
# =====================================================

class GateProtoNet(nn.Module):

    def __init__(
        self,
        num_classes=7,
        prototypes_per_class=3
    ):

        super().__init__()

        self.num_classes = num_classes

        self.prototypes_per_class = (
            prototypes_per_class
        )

        # Frequency-aware feature extraction
        self.dwt_stem = DWTStem(64)

        # Local feature extraction
        self.local_path = LocalPath(128)

        # Global feature extraction
        self.global_path = GlobalPath(128)

        # Adaptive feature fusion
        self.gate_fusion = GateFusion(128)

        # Prototype classification
        self.prototype_head = PrototypeHead(
            channels=128,
            num_classes=num_classes,
            prototypes_per_class=prototypes_per_class
        )

    def forward(self, x):

        x = self.dwt_stem(x)

        local_features = self.local_path(x)

        global_features = self.global_path(x)

        fused_features = self.gate_fusion(
            local_features,
            global_features
        )

        logits, similarities = self.prototype_head(
            fused_features
        )

        return logits, similarities


# =====================================================
# 7. MODEL TESTING
# =====================================================

if __name__ == "__main__":

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    NUM_CLASSES = 7

    PROTOTYPES_PER_CLASS = 3

    model = GateProtoNet(
        num_classes=NUM_CLASSES,
        prototypes_per_class=PROTOTYPES_PER_CLASS
    ).to(DEVICE)

    sample = torch.randn(
        16,
        3,
        224,
        224
    ).to(DEVICE)

    with torch.no_grad():

        logits, similarities = model(sample)

    print("\n========== GATEPROTONET MODEL TEST ==========")

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("Input shape:", sample.shape)

    print("Logits shape:", logits.shape)

    print(
        "Prototype similarity shape:",
        similarities.shape
    )

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        "Total parameters:",
        total_parameters
    )

    print("\nExpected logits: [16, 7]")

    print(
        "Expected similarities: [16, 7, 3]"
    )

    assert logits.shape == (16, 7)

    assert similarities.shape == (16, 7, 3)

    print(
        "\nSEVEN-CLASS GATEPROTONET MODEL READY!"
    )