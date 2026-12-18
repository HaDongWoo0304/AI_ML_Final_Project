"""Normalized 83-dimensional pose features for Temporal CNN only."""
import numpy as np

# MediaPipe Pose 33 indexing: 11/12 shoulder; 23/24 hip; 25/26 knee;
# 27/28 ankle; 29/30 heel; 31/32 foot index.
SELECTED = np.array([11,12,23,24,25,26,27,28,29,30,31,32])
FEATURE_DIM = 36 + 36 + 11


def _angle(a, b, c):
    u = a-b
    v = c-b
    cos = np.sum(u*v, axis=-1) / (np.linalg.norm(u, axis=-1)*np.linalg.norm(v, axis=-1)+1e-6)
    return np.arccos(np.clip(cos, -1, 1)) / np.pi


def canonical_pose(xyz):
    """Pelvis-origin, torso-scale and approximate horizontal hip-axis orientation.

    Uses one yaw and one size per window to avoid frame-to-frame jitter.
    Does not guarantee camera-view invariance; 3D estimation may differ by view.
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.ndim != 3 or xyz.shape[1:] != (33,3):
        raise ValueError(f'Expected (T,33,3), got {xyz.shape}')
    center = (xyz[:,23,:]+xyz[:,24,:])/2
    shoulders = (xyz[:,11,:]+xyz[:,12,:])/2
    torso = np.linalg.norm(shoulders-center, axis=-1)
    scale = max(float(np.median(torso)), 0.15)
    aligned = (xyz-center[:,None,:])/scale
    right = (aligned[:,24,:]-aligned[:,23,:]).mean(axis=0)
    right[1] = 0
    length = np.linalg.norm(right)
    if length > 1e-4:
        right /= length
        forward = np.array([-right[2], 0, right[0]], dtype=np.float32)
        old = aligned.copy()
        aligned[...,0] = (old*right).sum(axis=-1)
        aligned[...,2] = (old*forward).sum(axis=-1)
    return aligned.astype(np.float32)


def feature_sequence(motion, mode='temporal_cnn'):
    if mode != 'temporal_cnn':
        raise ValueError(f'Only temporal_cnn is supported: {mode}')
    motion = np.asarray(motion, dtype=np.float32)
    p = canonical_pose(motion)
    coords = p[:, SELECTED].reshape(len(p), -1)
    vel = np.zeros_like(coords)
    vel[1:] = coords[1:] - coords[:-1]
    left_knee_angle = _angle(p[:,23],p[:,25],p[:,27])
    right_knee_angle = _angle(p[:,24],p[:,26],p[:,28])
    left_hip_angle = _angle(p[:,11],p[:,23],p[:,25])
    right_hip_angle = _angle(p[:,12],p[:,24],p[:,26])
    shoulders = (p[:,11]+p[:,12])/2
    torso_tilt = _angle(shoulders, np.zeros_like(shoulders),
                        np.broadcast_to(np.array([0,1,0],dtype=np.float32),shoulders.shape))
    ankle_span = np.linalg.norm(p[:,27,[0,2]]-p[:,28,[0,2]], axis=-1)
    knee_span = np.linalg.norm(p[:,25,[0,2]]-p[:,26,[0,2]], axis=-1)
    ankle_y_delta = p[:,27,1]-p[:,28,1]
    knee_y_delta = p[:,25,1]-p[:,26,1]
    hip_to_ankle = -(p[:,27,1]+p[:,28,1])/2
    ankle_z_delta = p[:,27,2]-p[:,28,2]
    extra = np.stack([left_knee_angle,right_knee_angle,left_hip_angle,right_hip_angle,
                      torso_tilt,ankle_span,knee_span,ankle_y_delta,knee_y_delta,
                      hip_to_ankle,ankle_z_delta],axis=-1)
    result = np.concatenate([coords, vel, extra],axis=-1).astype(np.float32)
    assert result.shape[-1] == FEATURE_DIM
    return result


def transform_batch(X, mode):
    X = np.asarray(X, dtype=np.float32)
    return np.stack([feature_sequence(x, mode) for x in X]).astype(np.float32)
