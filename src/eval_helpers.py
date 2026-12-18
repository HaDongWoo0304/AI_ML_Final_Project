import csv
from pathlib import Path
import numpy as np
import torch
from .config import DATA, LABELS
from .features import transform_batch
from .metrics import stats, video_level


def read_split(split):
    dataset=DATA/'dataset'
    X=np.load(dataset/f'X_{split}.npy')
    y=np.load(dataset/f'y_{split}.npy')
    with open(dataset/f'meta_{split}.csv',newline='',encoding='utf-8-sig') as f:
        meta=list(csv.DictReader(f))
    if len(meta)!=len(y):
        raise ValueError(f'Metadata length does not match X/y: {split}')
    return X,y,meta


def infer_probabilities(model,X,model_name,device,batch_size=64):
    model.eval()
    feat=transform_batch(X,model_name)
    probs=[]
    with torch.no_grad():
        for offset in range(0,len(feat),batch_size):
            batch=torch.from_numpy(feat[offset:offset+batch_size]).to(device)
            probs.append(torch.softmax(model(batch),dim=1).cpu().numpy())
    return np.concatenate(probs)


def evaluate(model, X, y, meta, model_name, device):
    probs=infer_probabilities(model,X,model_name,device)
    pred=probs.argmax(axis=-1)
    win=stats(y,pred,len(LABELS))
    videos=video_level(probs,y,meta)
    vid=stats([v['actual'] for v in videos],[v['predicted'] for v in videos],len(LABELS))
    return dict(window=win,video=vid,videos=videos,probs=probs,pred=pred)
