"""Create a before/after pose view and knee/hip angle traces for final slides."""
import argparse
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import DATA,ROOT
from src.pose_io import load_npz_segments
from src.features import canonical_pose, _angle

EDGES=[(11,12),(11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
       (27,29),(28,30),(29,31),(30,32)]

def draw_skeleton(ax,pts,x_axis=0,y_axis=1):
    for a,b in EDGES:
        ax.plot([pts[a,x_axis],pts[b,x_axis]],[pts[a,y_axis],pts[b,y_axis]],linewidth=2)
    ax.scatter(pts[[11,12,23,24,25,26,27,28],x_axis],
               pts[[11,12,23,24,25,26,27,28],y_axis],s=15)
    ax.axis('equal');ax.grid(alpha=.2)
    ax.set_xlabel(('x','y','z')[x_axis]);ax.set_ylabel(('x','y','z')[y_axis])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--video-id',required=True)
    args=ap.parse_args()
    path=DATA/'keypoints'/f'{args.video_id}.npz'
    segments,fps=load_npz_segments(path)
    frames,xyz=max(segments,key=lambda r:len(r[0]))
    normalized=canonical_pose(xyz)
    idx=len(xyz)//2
    fig,axes=plt.subplots(2,3,figsize=(13,7),dpi=140)
    draw_skeleton(axes[0,0],xyz[idx],0,1)
    axes[0,0].set_title('Raw 3D world pose (XY projection)')
    draw_skeleton(axes[0,1],normalized[idx],0,1)
    axes[0,1].set_title('Pelvis-centered / scale-normalized (XY)')
    draw_skeleton(axes[0,2],normalized[idx],2,1)
    axes[0,2].set_title('Normalized side projection (ZY)')
    t=(frames-frames[0])/fps
    knees=[_angle(normalized[:,23],normalized[:,25],normalized[:,27]),
           _angle(normalized[:,24],normalized[:,26],normalized[:,28])]
    hips=[_angle(normalized[:,11],normalized[:,23],normalized[:,25]),
          _angle(normalized[:,12],normalized[:,24],normalized[:,26])]
    axes[1,0].plot(t,knees[0]*180,label='left knee')
    axes[1,0].plot(t,knees[1]*180,label='right knee')
    axes[1,0].set_title('Knee flexion proxy (degrees)')
    axes[1,1].plot(t,hips[0]*180,label='left hip')
    axes[1,1].plot(t,hips[1]*180,label='right hip')
    axes[1,1].set_title('Hip angle proxy (degrees)')
    hip_to_ankle=-(normalized[:,27,1]+normalized[:,28,1])/2
    axes[1,2].plot(t,hip_to_ankle,label='hip-to-ankle (normalized)')
    axes[1,2].set_title('Lower-body vertical span')
    for ax in axes[1,:]:
        ax.set_xlabel('Time in clip (s)'); ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.suptitle(f'{args.video_id}: raw vs normalized pose and joint motion',fontsize=13)
    fig.tight_layout()
    dst=ROOT/'reports'/f'pose_analysis_{args.video_id}.png'
    dst.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dst)
    plt.close(fig)
    print('Saved:',dst)
    print('Visualization compares coordinate alignment, not proof of classification improvement.')

if __name__=='__main__':
    main()
