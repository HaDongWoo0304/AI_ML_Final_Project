"""Video-to-NPZ and frame-contiguous pose window loading."""
from pathlib import Path
import numpy as np

JOINTS = 33


def extract_to_npz(video_path, output_path, start_s=0.0, end_s=None):
    """Extract MediaPipe world landmarks (33 xyz) with original frame IDs.

    Import dependencies only when actually extracting videos.
    """
    import cv2
    import mediapipe as mp
    video_path, output_path = Path(video_path), Path(output_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f'Could not open video: {video_path}')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps < 1:
        capture.release()
        raise ValueError(f'Invalid video FPS for {video_path}: {fps}')
    start = int(round(float(start_s or 0) * fps))
    end = int(round(float(end_s) * fps)) if end_s is not None else None
    if end is not None and end <= start:
        raise ValueError('end_s must be greater than start_s')
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    rows = []
    read = 0
    valid = 0
    try:
        with mp.solutions.pose.Pose(static_image_mode=False,
                 model_complexity=2, smooth_landmarks=True,
                 min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            current = start
            while True:
                if end is not None and current >= end:
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)
                if result.pose_world_landmarks is not None:
                    lms = result.pose_world_landmarks.landmark
                    if len(lms) == JOINTS:
                        for j, lm in enumerate(lms):
                            rows.append([current-start, j, lm.x, -lm.y, lm.z, lm.visibility])
                        valid += 1
                current += 1
                read += 1
    finally:
        capture.release()
    if not rows:
        raise RuntimeError(f'No 3D pose detected in {video_path}')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, data=np.array(rows, dtype=np.float32), fps=np.float32(fps),
                        scanned_frames=read, detected_frames=valid)
    return {'fps': fps, 'frames': read, 'detected': valid, 'coverage': valid / max(read, 1)}


def load_npz_segments(path, max_interpolation_gap=2):
    """Return [(frame_ids, xyz)], fps. Never bridge a gap larger than max_interpolation_gap."""
    path = Path(path)
    with np.load(path, allow_pickle=True) as npz:
        if 'data' not in npz:
            raise ValueError(f'Missing NPZ data key: {path}')
        data = np.asarray(npz['data'], dtype=np.float64)
        fps = float(npz['fps']) if 'fps' in npz else 30.0
    if data.ndim != 2 or data.shape[1] < 6:
        raise ValueError(f'Expected rows [frame,landmark,x,y,z,visibility]: {path} {data.shape}')
    if not np.isfinite(data).all():
        raise ValueError(f'Non-finite pose data in {path}')
    ids = np.unique(data[:, 0].astype(np.int64))
    complete = []
    for idx in ids:
        rows = data[data[:, 0].astype(np.int64) == idx]
        inds = rows[:, 1].astype(int)
        if len(rows) != JOINTS or len(set(inds)) != JOINTS or sorted(inds.tolist()) != list(range(JOINTS)):
            continue
        positions = rows[np.argsort(inds), 2:5].astype(np.float32)
        complete.append((idx, positions))
    if not complete:
        raise ValueError(f'No frames with all {JOINTS} joints: {path}')
    groups = []
    cur = [complete[0]]
    for frame in complete[1:]:
        if frame[0] - cur[-1][0] > max_interpolation_gap + 1:
            groups.append(cur)
            cur = [frame]
        else:
            cur.append(frame)
    groups.append(cur)
    segments = []
    for grp in groups:
        frames = np.array([p[0] for p in grp], dtype=int)
        xyz = np.array([p[1] for p in grp], dtype=np.float32)
        full_frames = np.arange(frames[0], frames[-1]+1, dtype=int)
        if len(full_frames) == len(frames):
            out = xyz
        else:
            out = np.empty((len(full_frames), JOINTS, 3), dtype=np.float32)
            for j in range(JOINTS):
                for c in range(3):
                    out[:, j, c] = np.interp(full_frames, frames, xyz[:, j, c])
        segments.append((full_frames, out))
    return segments, fps


def windows_from_npz(path, seq_length, stride):
    segments, fps = load_npz_segments(path)
    result = []
    for ids, xyz in segments:
        for start in range(0, len(xyz)-seq_length+1, stride):
            w = xyz[start:start+seq_length]
            if np.isfinite(w).all():
                result.append((w, int(ids[start]), int(ids[start+seq_length-1]), fps))
    return result
