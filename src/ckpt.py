from pathlib import Path
import torch
from .config import ROOT
from .models import create_model


def load_checkpoint(model_name, checkpoint='best', device='cpu'):
    path=ROOT/'checkpoints'/model_name/f'{checkpoint}.pth'
    if not path.exists():
        raise FileNotFoundError(f'Model not trained: {path}. Run scripts/03_train.py first.')
    try:
        pkg=torch.load(path,map_location=device,weights_only=True)
    except TypeError:  # older PyTorch compatible
        pkg=torch.load(path,map_location=device)
    if pkg['model_name']!=model_name:
        raise ValueError('Checkpoint model name mismatch')
    model=create_model(model_name,seq_length=int(pkg['seq_length']),num_classes=int(pkg['num_classes'])).to(device)
    model.load_state_dict(pkg['state_dict'])
    model.eval()
    return model,pkg
