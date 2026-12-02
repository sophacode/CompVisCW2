import torch
import torch.nn as nn

class CustomCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()

        # Stage 1: Learn low-level features (edges, borders, etc.)
        self.stage1 = nn.Sequential(
            # Parameters to learn stuff like edges
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # Parameters to learn stuff like contrast
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # Keep the most important features and reduce the size of the feature map
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Stage 2: Learn more complex features (shapes, textures, etc.)
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # Keep the most important features and reduce the size of the feature map
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Stage 3: Learn high level combinations and class-specific patterns
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128, classes)
        )

    # Define the forward pass of the model, essentially just the order of the layers we made
    def forward(self, x): #moved it to be outside in line with _init_ otherwise it won't run properly
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.classifier(x)