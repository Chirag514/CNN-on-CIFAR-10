from residual import Residual as residual
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResNet(nn.Module):
    def __init__(self, arch, num_classes=10, in_channels=3):
        super().__init__()

        # CIFAR-10 stem
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.in_channels = 64

        self.blocks = nn.Sequential()
        for i, (num_residuals, num_channels) in enumerate(arch):
            self.blocks.add_module(
                f"block{i+1}",
                self._make_block(
                    num_residuals,
                    num_channels,
                    first_block=(i == 0)
                )
            )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(arch[-1][1], num_classes)
        )


    def _make_block(self, num_residuals, num_channels, first_block=False):
        layers = []

        for i in range(num_residuals):
            if i == 0 and not first_block:
                layers.append(
                    residual(
                        self.in_channels,
                        num_channels,
                        stride=2,
                        use_1x1conv=True
                    )
                )
            else:
                layers.append(
                    residual(
                        self.in_channels,
                        num_channels
                    )
                )
            self.in_channels = num_channels

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.b1(x)
        x = self.blocks(x)
        x = self.classifier(x)
        return x