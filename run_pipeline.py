"""One-command reproduction: verify NPZ -> generate arrays -> train CNN -> evaluate val/test."""
import argparse
import subprocess
import sys
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def execute(*args):
    command=[sys.executable, str(ROOT/'scripts'/args[0]), *args[1:]]
    print('\n'+'='*76, flush=True)
    print('Running:', ' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)

def main():
    parser=argparse.ArgumentParser(description='Reproduce Temporal CNN from 21 included NPZ files')
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.epochs<1 or args.batch_size<1:
        parser.error('epochs and batch-size must be positive')
    # Preserve the submitted best checkpoint before training overwrites best.pth.
    submitted=ROOT/'checkpoints'/'temporal_cnn'/'best.pth'
    backup=ROOT/'checkpoints'/'temporal_cnn'/'submitted_best_backup.pth'
    if submitted.exists() and not backup.exists():
        shutil.copy2(submitted,backup)
        print('Original checkpoint copied to:',backup,flush=True)
    execute('00_verify_keypoints.py')
    execute('02_create_dataset.py','--seq-length','30','--stride','15')
    execute('03_train.py','--epochs',str(args.epochs),'--batch-size',str(args.batch_size),'--seed',str(args.seed))
    execute('04_evaluate.py','--split','val')
    execute('04_evaluate.py','--split','test')
    execute('05_predict_video.py','--input','data/keypoints/squat_test_01.npz')
    print('\nSUCCESS. Generated data/dataset/, checkpoints/temporal_cnn/, reports/temporal_cnn/.')
    print('Generated arrays, last.pth and evaluation reports are gitignored.')
    print('best.pth is tracked in the submission and was replaced by the newly trained model.')
    print('The prior checkpoint is preserved as submitted_best_backup.pth if it existed.')

if __name__=='__main__': main()
