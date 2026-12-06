"""Offline late-approach handover reference builder; no ROS/model/robot imports."""
import hashlib
from pathlib import Path
import numpy as np
from .approach_entry import window_from_bounds, summarize


def check_entry_grippers(state, open_threshold):
    """Handover approach preserves both EEFs; only the right grasp hand must be open."""
    if not all(np.isfinite(float(state[i])) for i in (7,15)):
        raise RuntimeError('Invalid handover entry gripper feedback')
    if abs(state[15]) > open_threshold:
        raise RuntimeError('Handover entry requires right hand open')


def late_window(rows, phase=(.70,.85)):
    rows=sorted(rows,key=lambda r:r['timestamp'])
    state=np.asarray([r['observation.state'] for r in rows],float)
    action=np.asarray([r['action'] for r in rows],float)
    t=np.asarray([r['timestamp'] for r in rows],float)
    if len(rows)<6 or state.shape!=(len(rows),16) or action.shape!=state.shape or not np.isfinite(state).all() or not np.isfinite(action).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid episode state/action/timestamps')
    if np.max(np.abs(state[0,[7,15]]))>.15 or np.max(np.abs(action[0,[7,15]]))>.15:
        raise ValueError('Episode does not start with open feedback and commands')
    # First closure command is the boundary, not delayed hand feedback.
    close=next((i for i in range(1,len(rows)) if action[i,15]>.15 or state[i,15]>.15),None)
    if close is None:raise ValueError('No right-hand closure boundary')
    q=state[:,8:15]
    smooth=np.asarray([np.median(q[max(0,i-2):min(close,i+3)],axis=0) for i in range(close)])
    moving=np.max(abs(smooth-np.median(q[:min(3,close)],axis=0)),axis=1)>.06
    start=next((i for i in range(max(0,close-2)) if np.all(moving[i:i+3])),None)
    if start is None or close-start<4:raise ValueError('No substantial pre-command approach')
    selected=window_from_bounds(rows,'right',start,close-1,phase)
    selected=[r for r in selected if max(abs(r['action'][i]) for i in (7,15))<=.15]
    if not selected:raise ValueError('No late samples with both commands and feedback open')
    return selected,dict(start_frame=int(rows[start]['frame_index']),preclose_frame=int(rows[close-1]['frame_index']),
                         closing_frame=int(rows[close]['frame_index']),boundary_source='first right command or feedback >0.15; conservative earliest boundary')


def build(dataset, previous_reference=None):
    import pyarrow.parquet as pq
    groups={};rows=[];sources=[];audit=[]
    for p in sorted(Path(dataset).glob('data/**/*.parquet')):
        sources.append(dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        rows+=pq.read_table(p,columns=['episode_index','frame_index','timestamp','observation.state','action']).to_pylist()
    for ep in sorted({int(r['episode_index']) for r in rows}):
        try:
            selected,bounds=late_window([r for r in rows if r['episode_index']==ep])
            groups[ep]=selected
            audit.append(dict(episode=ep,included=True,**bounds,frames=[int(r['frame_index']) for r in selected]))
        except ValueError as exc:audit.append(dict(episode=ep,included=False,reason=str(exc)))
    if len(groups)<8:raise ValueError('Fewer than eight usable late-approach episodes')
    stats=summarize(groups,'right')
    selection={'rule':'nearest measured sample to episode-balanced global center'}
    if previous_reference is not None:
        import json
        previous=json.loads(Path(previous_reference).read_text())
        ep=int(previous['representative']['episode'])
        if ep not in groups:raise ValueError('Previous representative episode has no valid late window')
        mean=np.asarray(stats['mean'])
        row=min(groups[ep],key=lambda r:np.linalg.norm(np.asarray(r['observation.state'][:7]+r['observation.state'][8:15])-mean))
        target=row['observation.state'][:7]+row['observation.state'][8:15]
        stats.update(target=target,representative=dict(episode=ep,frame=int(row['frame_index']),timestamp=float(row['timestamp']),approach_phase=row['approach_phase']),center_to_target_l2_rad=float(np.linalg.norm(np.asarray(target)-mean)))
        selection=dict(rule='nearest-to-global-center late sample within previous representative episode; preserve approach context',previous_reference=str(Path(previous_reference).resolve()),previous_sha256=hashlib.sha256(Path(previous_reference).read_bytes()).hexdigest())
    return dict(schema=1,skill='fallen',unit='radians',dataset=str(Path(dataset).resolve()),sources=sources,
        source='episode-balanced late approach (70-85%) BEFORE first closure command; actual measured reference with explicit selection audit',selection=selection,
        phase_range=[.70,.85],episodes=audit,**stats,review_status='pending',
        limitations='Fixed joint-space baseline, not bottle-relative pose alignment. Before command does not prove free space or absence of contact; requires visual review. No path collision certification.')


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--previous-reference')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    Path(args.output).write_text(json.dumps(build(args.dataset,args.previous_reference),indent=2)+'\n')
