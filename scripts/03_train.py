"""Train the Temporal CNN from train/val NPZ-derived arrays (never test data)."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, DATA, LABELS, SEQ_LENGTH, SEED
from src.models import create_model
from src.features import transform_batch
from src.eval_helpers import read_split, evaluate


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def train(model_name,epochs=30,batch_size=16,seed=SEED):
    set_seed(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        # Avoid slow oversubscribed thread pools on desktop/lab PCs.
        torch.set_num_threads(min(4, torch.get_num_threads()))
    X_train,y_train,_=read_split('train')
    X_val,y_val,m_val=read_split('val')
    tr=transform_batch(X_train,model_name)
    va=transform_batch(X_val,model_name)
    model=create_model(model_name,seq_length=X_train.shape[1],num_classes=len(LABELS)).to(device)
    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(model.parameters(),lr=0.001,
                      weight_decay=0.001)
    loader=DataLoader(TensorDataset(torch.from_numpy(tr),torch.from_numpy(y_train)),
                      batch_size=batch_size,shuffle=True)
    val_t=torch.from_numpy(va).to(device)
    val_label=torch.from_numpy(y_val).to(device)
    checkpoint_dir=ROOT/'checkpoints'/model_name
    checkpoint_dir.mkdir(parents=True,exist_ok=True)
    report_dir=ROOT/'reports'/model_name
    report_dir.mkdir(parents=True,exist_ok=True)
    best_score=(-1.,-1.)
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        total_loss=0.
        hit=0
        for batch,labels in loader:
            batch,labels=batch.to(device),labels.to(device)
            optimizer.zero_grad()
            logits=model(batch)
            loss=criterion(logits,labels)
            loss.backward()
            optimizer.step()
            total_loss+=float(loss.item())*len(labels)
            hit+=int((logits.argmax(1)==labels).sum().item())
        model.eval()
        with torch.no_grad():
            logits=model(val_t)
            val_loss=float(criterion(logits,val_label).item())
            prob=torch.softmax(logits,dim=1).cpu().numpy()
        from src.metrics import stats, video_level
        pred=prob.argmax(axis=1)
        win=stats(y_val,pred,len(LABELS))
        vresults=video_level(prob,y_val,m_val)
        vid=stats([v['actual'] for v in vresults],[v['predicted'] for v in vresults],len(LABELS))
        row=dict(epoch=epoch,train_loss=total_loss/len(tr),train_acc=hit/len(tr),
                 val_loss=val_loss,val_window_acc=win['accuracy'],val_window_macro_f1=win['macro_f1'],
                 val_video_acc=vid['accuracy'],val_video_macro_f1=vid['macro_f1'])
        history.append(row)
        print(f"{model_name:14s} Epoch {epoch:02d}/{epochs} | "
            f"Train Acc {row['train_acc']:.3f} | Val win F1 {row['val_window_macro_f1']:.3f} | "
            f"Val video F1 {row['val_video_macro_f1']:.3f} | Val video Acc {row['val_video_acc']:.3f}")
        score=(vid['macro_f1'],win['macro_f1'])
        if score>best_score:
            best_score=score
            torch.save({'state_dict':model.state_dict(),'model_name':model_name,
                'num_classes':len(LABELS),'seq_length':X_train.shape[1],
                'selection_metric':'val_video_macro_f1 (tie: val_window_macro_f1)',
                'best_epoch':epoch,'val_video_macro_f1':vid['macro_f1'],
                'val_video_acc':vid['accuracy'],'labels':LABELS,
                'seed':seed},checkpoint_dir/'best.pth')
    torch.save({'state_dict':model.state_dict(),'model_name':model_name,
            'num_classes':len(LABELS),'seq_length':X_train.shape[1],
            'best_epoch':epochs,'labels':LABELS,'seed':seed},checkpoint_dir/'last.pth')
    with open(report_dir/'history.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]))
        writer.writeheader(); writer.writerows(history)
    with open(report_dir/'run_config.json','w',encoding='utf-8') as f:
        json.dump({'model_name':model_name,'epochs':epochs,'batch_size':batch_size,
            'lr':0.001,'weight_decay':0.001,
            'seed':seed,'train_windows':len(tr),'val_windows':len(va),
            'selection_metric':'video_macro_f1, tied by window_macro_f1',
            'note':'No test data used for training/early model selection'},f,indent=2)
    print('Saved best/last checkpoints at',checkpoint_dir)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--seed',type=int,default=SEED)
    args=ap.parse_args()
    train('temporal_cnn',args.epochs,args.batch_size,args.seed)

if __name__=='__main__':
    main()
