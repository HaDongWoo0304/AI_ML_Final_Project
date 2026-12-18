"""Only materialize train/validation windows; preserve independent test set."""
import argparse
import csv
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import DATA, LABELS, SEQ_LENGTH, STRIDE
from src.manifest import load_manifest, missing_metadata
from src.dataset import rows_to_windows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seq-length',type=int,default=SEQ_LENGTH)
    ap.add_argument('--stride',type=int,default=STRIDE)
    ap.add_argument('--allow-missing-metadata', action='store_true', help=argparse.SUPPRESS)
    args=ap.parse_args()
    if args.seq_length<5 or args.stride<1:
        raise ValueError('seq-length >= 5 and stride >= 1 required')
    rows=load_manifest(splits={'train','val'})
    missing = missing_metadata(rows)
    dst=DATA/'dataset'
    dst.mkdir(parents=True,exist_ok=True)
    for split in ('train','val'):
        X,y,meta=rows_to_windows([r for r in rows if r['split']==split],seq_length=args.seq_length,stride=args.stride)
        np.save(dst/f'X_{split}.npy',X)
        np.save(dst/f'y_{split}.npy',y)
        with open(dst/f'meta_{split}.csv','w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(meta[0]))
            writer.writeheader()
            writer.writerows(meta)
        vids=Counter(m['class_name'] for m in {m['video_id']:m for m in meta}.values())
        wins=Counter(m['class_name'] for m in meta)
        print(f'{split}: X={X.shape} videos={dict(vids)}, windows={dict(wins)}')
    with open(dst/'labels.json','w',encoding='utf-8') as f:
        json.dump(LABELS,f,ensure_ascii=False,indent=2)
    with open(dst/'dataset_info.json','w',encoding='utf-8') as f:
        json.dump({'seq_length':args.seq_length,'stride':args.stride,
            'split_by':'video' if missing else 'video and source person/session',
            'subject_session_metadata_complete':not missing,
            'missing_metadata':missing,
            'test_set':'held out and not used in training'},f,indent=2)
    print('Dataset prepared. Test video keypoints intentionally NOT included in train/val arrays.')

if __name__=='__main__':
    main()
