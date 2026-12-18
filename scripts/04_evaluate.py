"""Held-out video/window metrics. Test set NEVER used in 03_train.py."""
import argparse
import csv
import json
import sys
import warnings
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, LABELS
from src.eval_helpers import read_split, evaluate
from src.ckpt import load_checkpoint
from src.dataset import rows_to_windows
from src.manifest import load_manifest


def draw_confusion(matrix,names,path,title):
    fig, ax=plt.subplots(figsize=(5.3,4.5),dpi=135)
    ax.imshow(matrix,cmap='Blues')
    ax.set_xticks(range(len(names)),names,rotation=20)
    ax.set_yticks(range(len(names)),names)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j,i,str(int(matrix[i,j])),va='center',ha='center',color='black')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def evaluate_one(model_name,split='val',checkpoint='best'):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model,pkg=load_checkpoint(model_name,checkpoint,device)
    if split=='val':
        X,y,meta=read_split(split)
    else:
        # Pull test NPZ independently from the manifest after model selection is finished.
        with warnings.catch_warnings(record=True) as audit_warnings:
            warnings.simplefilter('always', UserWarning)
            rows=load_manifest(splits={'test'})
        split_warnings = [str(item.message) for item in audit_warnings]
        for message in split_warnings:
            print(f'WARNING: {message}', file=sys.stderr)
        if not rows:
            raise ValueError('No test videos registered in manifest.csv')
        with open(ROOT/'data'/'dataset'/'dataset_info.json',encoding='utf-8') as f:
            stride=int(json.load(f)['stride'])
        X,y,meta=rows_to_windows(rows,seq_length=int(pkg['seq_length']),stride=stride)
    if X.shape[1]!=int(pkg['seq_length']):
        raise ValueError('Sequence length mismatch with checkpoint')
    results=evaluate(model,X,y,meta,model_name,device)
    report=ROOT/'reports'/model_name
    report.mkdir(parents=True,exist_ok=True)
    ids=list(LABELS)
    summary={'model':model_name,'checkpoint':checkpoint,'split':split,
             'windows':int(len(y)),'videos':int(len(results['videos'])),
             'window_accuracy':results['window']['accuracy'],
             'window_macro_f1':results['window']['macro_f1'],
             'video_accuracy':results['video']['accuracy'],
             'video_macro_f1':results['video']['macro_f1'],
             'best_epoch':pkg.get('best_epoch')}
    if split == 'test':
        summary['split_validation_warnings'] = split_warnings
    with open(report/f'{split}_{checkpoint}_metrics.json','w',encoding='utf-8') as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)
    with open(report/f'{split}_{checkpoint}_video_predictions.csv','w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['video_id','actual','predicted','confidence','windows'])
        writer.writeheader()
        for v in results['videos']:
            writer.writerow({**v,'actual':ids[v['actual']],'predicted':ids[v['predicted']]})
    with open(report/f'{split}_{checkpoint}_window_predictions.csv','w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(meta[0])+['predicted'])
        writer.writeheader()
        for m,p in zip(meta,results['pred']):
            writer.writerow({**m,'predicted':ids[p]})
    for scale in ['window','video']:
        conf=results[scale]['confusion']
        draw_confusion(conf,ids,report/f'{split}_{checkpoint}_{scale}_confusion.png',
                       f'{model_name} {split}: {scale} confusion')
        print(f'{scale:6s} Acc {results[scale]["accuracy"]:.1%} '
              f'Macro F1 {results[scale]["macro_f1"]:.3f}')
        print('Actual rows / Predicted columns:')
        print(conf)
    print('Saved:',report)
    return summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=['val','test'],default='val')
    ap.add_argument('--checkpoint',choices=['best','last'],default='best')
    args=ap.parse_args()
    print('\n=== temporal_cnn', args.split, '===')
    evaluate_one('temporal_cnn', args.split, args.checkpoint)

if __name__=='__main__':
    main()
