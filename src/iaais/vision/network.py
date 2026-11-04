"""EfficientNet-B0 architecture and differential fine-tuning configuration."""
import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class VisionNetwork(nn.Module):
    def __init__(self, *, pretrained=True):
        super().__init__()
        self.pretrained = pretrained
        self.model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        self.model.classifier[1] = nn.Linear(self.model.classifier[1].in_features, 3)
    def forward(self, x): return self.model(x)
    def train(self, mode=True):
        super().train(mode)
        for layer in self.model.modules():
            if isinstance(layer, nn.BatchNorm2d): layer.eval()
        return self
    def configure_phase(self, phase):
        if phase not in (1,2): raise ValueError('Expected phase 1 or 2')
        if not self.pretrained: raise ValueError('Cannot freeze untrained backbone')
        for p in self.model.features.parameters(): p.requires_grad_(False)
        if phase == 2:
            for p in self.model.features[6:].parameters(): p.requires_grad_(True)
        groups = [{'params': self.model.classifier.parameters(), 'lr': .001 if phase == 1 else .0001}]
        if phase == 2: groups.append({'params': [p for p in self.model.features.parameters() if p.requires_grad], 'lr': .00001})
        self.train(self.training)
        return torch.optim.AdamW(groups)
