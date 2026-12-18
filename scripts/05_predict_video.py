"""Predict an unseen MP4 or pre-extracted NPZ with a chosen trained model."""
import argparse
import json
import tempfile
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.ckpt import load_checkpoint
from src.config import LABELS, STRIDE
from src.features import transform_batch
from src.pose_io import extract_to_npz, windows_from_npz


def predict(path,model_name,checkpoint):
    path=Path(path)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model,pkg=load_checkpoint(model_name,checkpoint,device)
    with tempfile.TemporaryDirectory() as tmp:
        if path.suffix.lower()=='.npz':
            npz=path
        elif path.suffix.lower() in ('.mp4','.mov','.avi','.mkv'):
            npz=Path(tmp)/'test_pose.npz'
            info=extract_to_npz(path,npz)
            print('Pose detection coverage:',f"{info['coverage']:.1%}")
        else:
            raise ValueError('Use a local video (.mp4 etc.) or .npz')
        info_path=Path(__file__).resolve().parents[1]/'data'/'dataset'/'dataset_info.json'
        with open(info_path,encoding='utf-8') as f:
            stride=int(json.load(f)['stride'])
        windows=windows_from_npz(npz,int(pkg['seq_length']),stride)
        if not windows:
            raise ValueError(f'Not enough consecutive pose frames for {pkg["seq_length"]} frame input')
        X=np.stack([w[0] for w in windows])
        features=transform_batch(X,model_name)
        probs=[]
        model.eval()
        with torch.no_grad():
            for i in range(0,len(features),64):
                probs.append(torch.softmax(model(torch.tensor(features[i:i+64],device=device)),dim=1).cpu().numpy())
        probs=np.concatenate(probs)
    avg=probs.mean(axis=0)
    print('Model:',model_name,'| Checkpoint:',checkpoint,'| Windows:',len(windows))
    for name,idx in LABELS.items():
        print(f'{name:10s}: {avg[idx]:.3f}')
    print('Predicted:',list(LABELS)[int(avg.argmax())])
    print('Note: average softmax is a model score, not a calibrated confidence guarantee.')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True,help='MP4 or NPZ file')
    ap.add_argument('--checkpoint',choices=['best','last'],default='best')
    args=ap.parse_args()
    predict(args.input,'temporal_cnn',args.checkpoint)

if __name__=='__main__':
    main()
