"""Offline Normal early-right-approach handoff; no ROS/model or control imports."""
import hashlib
import json
from pathlib import Path
import numpy as np


def load_handoff(path,lower=None,upper=None):
    from .recovery_entry import joints
    d=json.loads(Path(path).read_text());q=joints(d['target'],14)
    if d.get('schema')!=1 or d.get('stage')!='left_empty_right_early_approach' or d.get('unit')!='radians':raise ValueError('Invalid Normal handoff reference')
    digest=hashlib.sha256(json.dumps(q,separators=(',',':')).encode()).hexdigest()
    if d.get('review_status')!='accepted' or digest!=d.get('review',{}).get('target_sha256'):raise ValueError('Unreviewed or modified Normal handoff pose')
    if lower is not None and any(not lo<=v<=hi for v,lo,hi in zip(q,joints(lower,14),joints(upper,14))):raise ValueError('Normal handoff outside joint limits')
    return dict(target=q,source=d['source'],representative=d['representative'],reference_file=str(Path(path).resolve()))


def candidates_in_episode(rows):
    """First-cycle candidates; phase is joint arc since left release, not contact distance."""
    g=sorted(rows,key=lambda r:r['frame_index']);v=np.asarray([r['observation.state'] for r in g],float);n=len(g)
    if v.ndim!=2 or v.shape[1]!=16 or not np.isfinite(v).all():return []
    rc=next((i for i in range(n-2) if np.all(v[i:i+3,15]>=.5)),None)
    lc=next((i for i in range(rc or 0) if np.all(v[i:i+3,7]>=.5)),None)
    lo=next((i for i in range((lc or 0)+3,rc or 0) if np.all(v[i:i+3,7]<=.15)),None) if lc is not None else None
    if lo is None or rc-lo<5:return []
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(v[lo:rc,8:15],axis=0),axis=1))]
    if arc[-1]<.15:return []
    phase=arc/arc[-1];found=[]
    for i in range(lo+3,rc-3):
        if not .08<=phase[i-lo]<=.30:continue
        window=v[i-2:i+4]
        if np.any(np.abs(window[:,[7,15]])>.15):continue
        quiet=float(np.max(np.ptp(window[:,:7],axis=0)))
        if quiet>.04:continue
        row=g[i];state=v[i]
        found.append(dict(episode=int(row['episode_index']),frame=int(row['frame_index']),timestamp=float(row['timestamp']),
            right_phase=float(phase[i-lo]),left_range_rad=quiet,left_release_frame=int(g[lo]['frame_index']),
            right_close_frame=int(g[rc]['frame_index']),target=state[:7].tolist()+state[8:15].tolist()))
    return found


def scan(dataset):
    import pyarrow.parquet as pq
    from collections import defaultdict
    groups=defaultdict(list);sources=[]
    for p in sorted(Path(dataset).glob('data/**/*.parquet')):
        sources.append(dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        for row in pq.read_table(p,columns=['episode_index','frame_index','timestamp','observation.state']).to_pylist():groups[row['episode_index']].append(row)
    found=[]
    for ep,g in sorted(groups.items()):
        choices=candidates_in_episode(g)
        if choices:found.append(min(choices,key=lambda r:abs(r['right_phase']-.18)))
    return dict(episodes_scanned=len(groups),sources=sources,candidates=found,
                method='First cycle: left released; both hands open; left <=0.04rad range over 0.5s; right joint-arc phase 8%-30%, representative nearest18%.')


def main():
    import argparse
    p=argparse.ArgumentParser(description='Offline Normal handoff candidate audit, not robot execution')
    p.add_argument('--dataset',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();result=scan(a.dataset);Path(a.output).write_text(json.dumps(result,indent=2));print(result['episodes_scanned'],len(result['candidates']))

if __name__=='__main__':main()
