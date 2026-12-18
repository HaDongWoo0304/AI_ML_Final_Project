"""Only the final Temporal CNN network (unchanged architecture from the uploaded project)."""
import torch
from torch import nn
from .features import FEATURE_DIM
from .config import SEQ_LENGTH

MODEL_NAMES = ('temporal_cnn',)

class TemporalCNN(nn.Module):
    """Model for (batch, 30 frames, 83 input features)."""
    def __init__(self, feature_dim=FEATURE_DIM, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(feature_dim, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        z = self.features(x.transpose(1, 2))
        return self.classifier(torch.cat([z.mean(dim=-1), z.amax(dim=-1)], dim=1))

def create_model(name='temporal_cnn', seq_length=SEQ_LENGTH, num_classes=3):
    if name != 'temporal_cnn':
        raise ValueError('Only temporal_cnn is available in this submission')
    return TemporalCNN(FEATURE_DIM, num_classes)
