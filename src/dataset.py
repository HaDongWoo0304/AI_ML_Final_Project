"""Shared, leakage-resistant dataset builder and inference load path."""
import numpy as np
from .config import DATA, LABELS, SEQ_LENGTH, STRIDE
from .pose_io import windows_from_npz


def rows_to_windows(rows, strict=True, seq_length=SEQ_LENGTH, stride=STRIDE):
    X,y,meta=[],[],[]
    for r in rows:
        path=DATA/'keypoints'/f'{r["video_id"]}.npz'
        if not path.exists():
            if strict:
                raise FileNotFoundError(f'Run 01_extract_keypoints.py first: {path}')
            print('WARNING missing',path)
            continue
        windows=windows_from_npz(path,seq_length,stride)
        if not windows:
            if strict:
                raise ValueError(f'No contiguous {seq_length} frame sequence: {r["video_id"]}; reduce missing detections or record longer video')
            print('WARNING too short',r['video_id'])
            continue
        for w,start,end,fps in windows:
            X.append(w)
            y.append(LABELS[r['class_name']])
            meta.append(dict(video_id=r['video_id'],class_name=r['class_name'],
                subject_id=r['subject_id'],session_id=r['session_id'],
                split=r['split'],start_frame=start,end_frame=end,
                start_s=round(start/fps,4),end_s=round(end/fps,4),fps=round(fps,3)))
    if not X:
        raise RuntimeError('No pose windows available')
    return np.stack(X).astype(np.float32),np.array(y,dtype=np.int64),meta
