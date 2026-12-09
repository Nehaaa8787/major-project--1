
import torch
import torch.nn as nn

class SeparableConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class XceptionScreening(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                3, 32, kernel_size=3,
                stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            SeparableConv(32, 64),
            nn.MaxPool2d(2),

            SeparableConv(64, 64),
            SeparableConv(64, 128),
            nn.MaxPool2d(2),

            SeparableConv(128, 128),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = XceptionScreening().to(device)

    sample = torch.randn(
        16, 3, 224, 224
    ).to(device)

    output = model(sample)

    print("Device:", device)
    print("Output shape:", output.shape)
    print("Parameters:",
          sum(p.numel() for p in model.parameters()))

    print("STAGE 1 MODEL READY!")