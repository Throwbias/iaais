"""Milestone 8 architecture. Random initialization is not a trained encoder."""
import torch
from torch import nn

class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(incoming, outgoing, 5, padding=2),
            nn.GroupNorm(8, outgoing), nn.ReLU(),
            nn.Conv1d(outgoing, outgoing, 3, padding=1), nn.GroupNorm(8, outgoing))
        self.skip = nn.Conv1d(incoming, outgoing, 1)
    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))

class SensorEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([ResidualBlock(6,32), ResidualBlock(32,64), ResidualBlock(64,128)])
        self.embedding = nn.Linear(128,64)
    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != 6 or x.shape[1] < 2:
            raise ValueError('Expected batch × samples × six SI-unit channels')
        if not torch.isfinite(x).all(): raise ValueError('Nonfinite sensor samples')
        x = x.transpose(1,2)
        for block in self.blocks: x = block(x)
        return self.embedding(x.mean(dim=-1))

class SensorTrainingModel(nn.Module):
    def __init__(self, classes):
        super().__init__()
        if classes < 2: raise ValueError('At least two classes required')
        self.encoder = SensorEncoder()
        self.head = nn.Linear(64, classes)
    def forward(self, x): return self.head(self.encoder(x))
    def configure_phase(self, phase, *, pretrained=False):
        if phase not in (1,2): raise ValueError('Expected phase 1 or 2')
        if not pretrained: raise ValueError('Do not freeze random weights; pretrain first')
        for p in self.encoder.parameters(): p.requires_grad_(False)
        if phase == 2:
            for layer in (self.encoder.blocks[-1], self.encoder.embedding):
                for p in layer.parameters(): p.requires_grad_(True)
        groups = [{'params': self.head.parameters(), 'lr': .001 if phase == 1 else .0001}]
        if phase == 2: groups.append({'params': [p for p in self.encoder.parameters() if p.requires_grad], 'lr': .00001})
        return torch.optim.AdamW(groups)
