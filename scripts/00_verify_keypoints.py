"""Preflight check for a GitHub checkout containing keypoint NPZs but no videos."""
import collections
import hashlib
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA, LABELS, SEQ_LENGTH, STRIDE
from src.manifest import load_manifest
from src.pose_io import windows_from_npz

def main():
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter('always')
        rows=load_manifest()
    print('Original source audit:')
    for notice in found:
        print('  WARNING:', notice.message)
    counts=collections.Counter()
    vids=collections.Counter()
    sha_seen={}
    for row in rows:
        vid=row['video_id']
        name=DATA/'keypoints'/f'{vid}.npz'
        if not name.is_file():
            raise FileNotFoundError(f'Keypoint NPZ missing: {name}')
        sha=hashlib.sha256(name.read_bytes()).hexdigest()
        if sha in sha_seen and sha_seen[sha]['split'] != row['split']:
            raise ValueError(f'Identical keypoint NPZ across splits: {sha_seen[sha]["video_id"]} and {vid}')
        sha_seen[sha]=row
        windows=windows_from_npz(name, SEQ_LENGTH, STRIDE)
        if not windows:
            raise ValueError(f'No valid {SEQ_LENGTH}-frame window in {name}')
        key=(row['split'],row['class_name'])
        counts[key]+=len(windows)
        vids[key]+=1
    if len(rows)!=21 or len(LABELS)!=3:
        raise ValueError(f'Expected 21 manifest rows / 3 classes, found {len(rows)} / {len(LABELS)}')
    for split,required in [('train',5),('val',1),('test',1)]:
        for label in LABELS:
            n=vids[(split,label)]
            if n!=required:
                raise ValueError(f'Expected {required} {split}/{label} videos, got {n}')
    for split in ['train','val','test']:
        total=sum(counts[(split,label)] for label in LABELS)
        print(f'{split:5s}: {sum(vids[(split,label)] for label in LABELS)} videos, {total} windows; '
              + ', '.join(f'{label}={counts[(split,label)]}' for label in LABELS))
    print('PASS: all 21 shipped NPZ files parsed; splits have correct video counts.')
    print('NOTE: original performer/recording-session identity was not fully verified.')

if __name__=='__main__': main()
