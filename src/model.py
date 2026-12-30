import torch
from torch import nn
from torchvision import models

class SimpleCNN(nn.Module):
    """Week 3'te taahhüt edilen 3 konvolüsyon katmanlı Baseline Model"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 112x112

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 56x56

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 28x28
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1)  # Son katmanda Sigmoid yok BCEWithLogitsLoss logits bekler
        )

    def forward(self, x):
        return self.classifier(self.features(x))

MODEL_NAMES = ['simple_cnn','resnet50','resnet18','densenet121','densenet169','resnet50_finetuned','densenet121_finetuned']
def build_model(name, dropout=0.4, pretrained=True):
    if name == 'simple_cnn':
        return SimpleCNN()
    base = name.replace('_finetuned','')
    constructors = {
        'resnet50': (models.resnet50, models.ResNet50_Weights),
        'resnet18': (models.resnet18, models.ResNet18_Weights),
        'densenet121': (models.densenet121, models.DenseNet121_Weights),
        'densenet169': (models.densenet169, models.DenseNet169_Weights)}
    constructor, weights = constructors[base]
    model = constructor(weights=weights.DEFAULT if pretrained else None)
    for param in model.parameters():
        param.requires_grad = False
    if name.endswith('_finetuned'):
        blocks = [model.layer4] if base.startswith('resnet') else [model.features.denseblock4, model.features.norm5]
        for block in blocks:
            for param in block.parameters():
                param.requires_grad = True
    attr = 'fc' if base.startswith('resnet') else 'classifier'
    head = nn.Sequential(nn.Linear(getattr(model, attr).in_features,128),nn.ReLU(),nn.Dropout(dropout),nn.Linear(128,1))
    setattr(model,attr,head)
    return model

def load_model(name, path, device):
    model = build_model(name, pretrained=False).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()
