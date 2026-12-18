"""Extract 3D pose from manifest videos, optionally downloading YouTube tutorials."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, DATA
from src.manifest import load_manifest
from src.pose_io import extract_to_npz


def download_youtube(url, filename):
    from pytubefix import YouTube
    yt = YouTube(url)
    streams = yt.streams.filter(progressive=True, file_extension='mp4')
    stream = streams.order_by('resolution').desc().first()
    if stream is None:
        stream = yt.streams.filter(file_extension='mp4').first()
    if stream is None:
        raise RuntimeError('No MP4 stream found; download manually and use video_path.')
    filename.parent.mkdir(parents=True,exist_ok=True)
    stream.download(output_path=str(filename.parent),filename=filename.name)
    return filename


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=['train','val','test','all'],default='all')
    ap.add_argument('--overwrite',action='store_true')
    ap.add_argument('--video-id',help='Extract just one video from manifest')
    ap.add_argument('--allow-missing-metadata', action='store_true', help=argparse.SUPPRESS)
    args=ap.parse_args()
    splits = None if args.split == 'all' else {args.split}
    rows=load_manifest(splits=splits)
    if args.video_id:
        rows=[r for r in rows if r['video_id']==args.video_id]
    if not rows:
        raise ValueError('No matching manifest rows.')
    for i,r in enumerate(rows,1):
        target=DATA/'keypoints'/f'{r["video_id"]}.npz'
        if target.exists() and not args.overwrite:
            print(f'[{i}/{len(rows)}] Skip existing: {target.name}')
            continue
        vid=Path(r['video_path'])
        if not vid.is_absolute():
            vid=ROOT/vid
        if not vid.exists():
            if r['youtube_url']:
                print('Downloading',r['video_id'])
                download_youtube(r['youtube_url'],vid)
                load_manifest(splits=splits)
            else:
                raise FileNotFoundError(f'Missing video: {vid} (add MP4 or youtube_url)')
        print(f'[{i}/{len(rows)}] Extract {r["video_id"]}: {vid.name}')
        info=extract_to_npz(vid,target,
              start_s=float(r['start_s']) if r['start_s'] else 0.0,
              end_s=float(r['end_s']) if r['end_s'] else None)
        print('  FPS {fps:.1f} | detected {detected}/{frames} ({coverage:.1%})'.format(**info))
        if info['coverage']<0.6:
            print('  WARNING: Low pose detection coverage. Review video quality.')

if __name__ == '__main__':
    main()
