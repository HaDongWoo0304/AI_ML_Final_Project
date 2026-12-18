from pathlib import Path
import numpy as np
import pytest
import torch
from src.config import ROOT, LABELS
from src.features import FEATURE_DIM, feature_sequence, canonical_pose
from src.models import MODEL_NAMES, create_model
from src.manifest import load_manifest
from src.pose_io import windows_from_npz
from src.dataset import rows_to_windows

def test_only_final_cnn_exists():
    assert MODEL_NAMES == ('temporal_cnn',)
    with pytest.raises(ValueError): create_model('baseline_mlp')
    model=create_model()
    model.eval()
    with torch.no_grad():
        assert model(torch.zeros(2,30,FEATURE_DIM)).shape==(2,3)

def test_original_input_shapes():
    x=np.ones((30,33,3),dtype=np.float32)
    assert canonical_pose(x).shape == x.shape
    assert feature_sequence(x,'temporal_cnn').shape == (30,83)
    with pytest.raises(ValueError): feature_sequence(x,'feature_mlp_nonexistent')

def test_provided_21_npz_files_and_windows():
    with pytest.warns(UserWarning): rows=load_manifest()
    assert len(rows)==21
    assert sorted(LABELS)==['hip_hinge','lunge','squat']
    expected={'train':270,'val':74,'test':40}
    for split,num in expected.items():
        selected=[row for row in rows if row['split']==split]
        assert len(selected)=={'train':15,'val':3,'test':3}[split]
        wins=sum(len(windows_from_npz(ROOT/'data'/'keypoints'/f'{row["video_id"]}.npz',30,15))
                 for row in selected)
        assert wins==num

def test_train_val_no_test_leakage():
    with pytest.warns(UserWarning): rows=load_manifest()
    X,y,meta=rows_to_windows([r for r in rows if r['split']=='train'])
    assert X.shape==(270,30,33,3)
    assert len(y)==270
    assert all(m['split']=='train' and '_test_' not in m['video_id'] for m in meta)
