from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
LABELS = {'hip_hinge': 0, 'lunge': 1, 'squat': 2}
SEQ_LENGTH = 30  # Professor's baseline window duration
STRIDE = 15
SEED = 42
