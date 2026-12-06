"""Normal pre-handover reference and EEF-preserving motion checks; offline helpers."""
import hashlib
import json
from pathlib import Path
import math
import numpy as np
from .approach_entry import summarize


def candidates(rows):
    rows=sorted(rows,key=lambda r:r['frame_index'])
    v=np.asarray([r['observation.state'] for r in rows],float);a=np.asarray([r['action'] for r in rows],float)
    rc=next((i for i in range(len(rows)-2) if np.all(v[i:i+3,15]>=.25) and np.all(a[i:i+3,15]>=.5)),None)
    if rc is None:return []
    lc=next((i for i in range(rc+3,len(rows)-1) if np.all(a[i:i+2,7]>=.5)),None)
    if lc is None:return []
    # First sustained left-arm movement after the right hand establishes its grasp.
    origin=np.median(v[max(0,rc-2):rc+1,:7],axis=0)
    moving=np.max(abs(v[:,:7]-origin),axis=1)>.04
    onset=next((i for i in range(rc+1,lc-2) if np.all(moving[i:i+3])),None)
    if onset is None:return []
    return [dict(rows[i],approach_phase=(i-onset)/max(1,lc-onset),left_motion_onset_frame=int(rows[onset]['frame_index']))
            for i in range(onset,min(onset+4,lc))
            if max(abs(v[i,7]),abs(a[i,7]))<=.15 and v[i,15]>=.25 and a[i,15]>=.5]



def build(dataset):
    import pyarrow.parquet as pq
    rows=[];sources=[];groups={}
    for p in sorted(Path(dataset).glob('data/**/*.parquet')):
        sources.append(dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        rows+=pq.read_table(p).to_pylist()
    for ep in sorted({int(r['episode_index']) for r in rows}):
        found=candidates([r for r in rows if r['episode_index']==ep])
        if found:groups[ep]=found
    if len(groups)<8:raise ValueError('Not enough Normal pre-handover episodes')
    return dict(schema=1,unit='radians',stage='normal_early_handover',dataset=str(Path(dataset).resolve()),sources=sources,
        source='Normal episode-balanced first 0.3 seconds after sustained left-arm movement onset with right hand held and left hand open; nearest actual 14-joint frame to global mean',
        **summarize(groups,'right'),review_status='pending')


def load_reference(path,lower=None,upper=None):
    from .recovery_entry import joints
    d=json.loads(Path(path).read_text());q=joints(d['target'],14)
    digest=hashlib.sha256(json.dumps(q,separators=(',',':')).encode()).hexdigest()
    if d.get('schema')!=1 or d.get('unit')!='radians' or d.get('stage')!='normal_early_handover':raise ValueError('Invalid handover resume reference')
    if d.get('review_status')!='accepted' or d.get('review',{}).get('target_sha256')!=digest:raise ValueError('Unreviewed handover resume pose')
    if lower is not None and any(not lo<=x<=hi for x,lo,hi in zip(q,lower,upper)):raise ValueError('Handover resume target outside joint limits')
    return dict(target=q,source=d['source'],representative=d['representative'],reference_file=str(Path(path).resolve()))


def holding_guard(initial_left,minimum_right=.25,left_tolerance=.15):
    def check(state):
        if not all(math.isfinite(float(state[i])) for i in (7,15)):raise RuntimeError('Invalid handover gripper feedback')
        if state[15]<minimum_right:raise RuntimeError('Right hand lost closure during handover interpolation')
        if abs(state[7]-initial_left)>left_tolerance:raise RuntimeError('Left hand changed during handover interpolation')
    return check
