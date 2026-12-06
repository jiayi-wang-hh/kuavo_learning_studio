"""Offline approach distribution and fixed measured center entry; no ROS/model imports."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def approach_window(rows, skill, phase=(.30,.50)):
    """Align movement onset -> closing onset by joint arc length, not wall time.

    Closing onset is a sensor proxy, not an observed contact annotation.
    Visual review/overrides can shorten the approach before building the distribution.
    """
    rows=sorted(rows,key=lambda r:r['timestamp'])
    state=np.asarray([r['observation.state'] for r in rows],float)
    if state.ndim!=2 or state.shape[1]!=16 or not np.isfinite(state).all():raise ValueError('Invalid episode state')
    hand=15 if skill=='right' else 7;side=slice(8,15) if skill=='right' else slice(0,7)
    t=np.asarray([r['timestamp'] for r in rows],float)
    if len(rows)<6 or np.any(np.diff(t)<=0):raise ValueError('Episode too short or time not increasing')
    if max(abs(state[0,i]) for i in (7,15))>.15:raise ValueError('Episode does not start with open hands')
    close=next((i for i in range(1,len(rows)-1) if np.all(state[i:i+2,hand]>.15)),None)
    if close is None:raise ValueError('No sustained closing onset')
    q=state[:,side]
    smooth=np.asarray([np.median(q[max(0,i-2):min(len(q),i+3)],axis=0) for i in range(len(q))])
    origin=np.median(q[:min(3,close)],axis=0)
    moving=np.max(abs(smooth-origin),axis=1)>.06
    start=next((i for i in range(max(0,close-2)) if np.all(moving[i:i+3])),None)
    if start is None or close-start<4:raise ValueError('No substantial pre-close approach')
    return window_from_bounds(rows,skill,start,close-1,phase),dict(
        start_frame=int(rows[start]['frame_index']),preclose_frame=int(rows[close-1]['frame_index']),
        closing_frame=int(rows[close]['frame_index']),boundary_source='motion onset and sustained closing onset proxy')


def window_from_bounds(rows,skill,start,end,phase):
    if not 0<=start<end<len(rows) or not 0<phase[0]<phase[1]<1:raise ValueError('Invalid approach bounds/phase')
    side=slice(8,15) if skill=='right' else slice(0,7)
    q=np.asarray([r['observation.state'][side] for r in rows],float)
    smooth=np.asarray([np.median(q[max(start,i-2):min(end+1,i+3)],axis=0) for i in range(start,end+1)])
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(smooth,axis=0),axis=1))]
    if arc[-1]<.08:raise ValueError('Approach motion too small')
    selected=[]
    for i,progress in enumerate(arc/arc[-1],start):
        state=np.asarray(rows[i]['observation.state'],float)
        if phase[0]<=progress<=phase[1] and max(abs(state[j]) for j in (7,15))<=.15:
            selected.append(dict(rows[i],approach_phase=float(progress)))
    if not selected:raise ValueError('No open-hand samples in middle approach')
    return selected


def summarize(groups,skill):
    """Each episode has unit mass, independent of duration/frame count."""
    samples=[];weights=[];means=[]
    for ep,rows in groups.items():
        q=np.asarray([r['observation.state'][:7]+r['observation.state'][8:15] for r in rows],float)
        if q.ndim!=2 or q.shape[1]!=14 or not np.isfinite(q).all():raise ValueError('Invalid approach joint samples')
        means.append(q.mean(axis=0));samples.extend(rows);weights.extend([1/len(q)]*len(q))
    q=np.asarray([r['observation.state'][:7]+r['observation.state'][8:15] for r in samples]);w=np.asarray(weights);w/=w.sum()
    center=np.sum(q*w[:,None],axis=0);delta=q-center;cov=(delta*w[:,None]).T@delta
    distances=np.linalg.norm(delta,axis=1);index=int(np.argmin(distances));row=samples[index]
    return dict(mean=center.tolist(),covariance=cov.tolist(),std=np.sqrt(np.diag(cov)).tolist(),
        target=q[index].tolist(),representative=dict(episode=int(row['episode_index']),frame=int(row['frame_index']),
            timestamp=float(row['timestamp']),approach_phase=row['approach_phase']),
        center_to_target_l2_rad=float(distances[index]),sample_distance_quantiles_rad=np.quantile(distances,[.1,.5,.9,.95]).tolist(),
        episode_means=np.asarray(means).tolist(),episode_count=len(groups),sample_count=len(q))


def build(dataset,skill,overrides=None):
    import pyarrow.parquet as pq
    rows=[];sources=[]
    for p in sorted(Path(dataset).glob('data/**/*.parquet')):
        sources.append(dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        rows+=pq.read_table(p,columns=['episode_index','frame_index','timestamp','observation.state']).to_pylist()
    if not rows:raise ValueError('Empty dataset')
    groups={};audit=[]
    overrides=overrides or {}
    for ep in sorted({int(r['episode_index']) for r in rows}):
        episode=sorted([r for r in rows if r['episode_index']==ep],key=lambda r:r['timestamp'])
        try:
            if str(ep) in overrides:
                item=overrides[str(ep)];frames=[int(r['frame_index']) for r in episode]
                a,b=frames.index(item['start_frame']),frames.index(item['end_frame'])
                selected=window_from_bounds(episode,skill,a,b,(.30,.50))
                bounds=dict(start_frame=item['start_frame'],preclose_frame=item['end_frame'],boundary_source='visual bounds override')
            else:selected,bounds=approach_window(episode,skill)
            groups[ep]=selected
            audit.append(dict(episode=ep,included=True,**bounds,frames=[int(r['frame_index']) for r in selected]))
        except ValueError as e:audit.append(dict(episode=ep,included=False,reason=str(e)))
    if len(groups)<8:raise ValueError('Fewer than eight valid approach episodes')
    stats=summarize(groups,skill)
    # Screening only: a two-mode fit is reported, never silently substituted for the global center.
    from sklearn.mixture import GaussianMixture
    means=np.asarray(stats['episode_means']);active=means[:,7:] if skill=='right' else means[:,:7]
    scale=np.maximum(active.std(axis=0),.03);z=(active-active.mean(axis=0))/scale
    fits=[GaussianMixture(n_components=k,covariance_type='diag',reg_covar=.05,random_state=0,n_init=5).fit(z) for k in (1,2)]
    labels=fits[1].predict(z);sizes=np.bincount(labels,minlength=2)
    separation=float(np.linalg.norm(fits[1].means_[0]-fits[1].means_[1]))
    bic_gain=float(fits[0].bic(z)-fits[1].bic(z))
    flag=bool(bic_gain>10)
    return dict(schema=1,skill=skill,unit='radians',dataset=str(Path(dataset).resolve()),sources=sources,
        source='episode-balanced middle-approach distribution; nearest measured frame to global 14-joint mean',
        phase_range=[.30,.50],episodes=audit,**stats,
        modality_screen=dict(two_vs_one_bic_gain=bic_gain,cluster_sizes=sizes.tolist(),standardized_separation=separation,review_required=flag,
            note='Heuristic warning, not a proof of unimodality; global center retained pending review.'),
        review_status='pending',limitations='Closing onset is not contact. Requires visual review of representative and phase samples. No path collision certification.')


def load_reference(path,skill,lower=None,upper=None):
    from .recovery_entry import joints
    data=json.loads(Path(path).read_text())
    if data.get('schema')!=1 or data.get('skill')!=skill or data.get('unit')!='radians':raise ValueError('Invalid approach reference')
    if data.get('review_status')!='accepted':raise ValueError('Approach center requires offline visual/distribution review')
    digest=hashlib.sha256(json.dumps(data['target'],separators=(',',':')).encode()).hexdigest()
    if data.get('review',{}).get('target_sha256')!=digest:raise ValueError('Approach target differs from reviewed pose')
    target=joints(data['target'],14)
    if (lower is None)!=(upper is None):raise ValueError('Require both joint limits')
    if lower is not None and any(not lo<=v<=hi for v,lo,hi in zip(target,joints(lower,14),joints(upper,14))):raise ValueError('Approach center outside joint limits')
    return dict(target=target,source=data['source'],reference_file=str(Path(path).resolve()),
        representative=data['representative'],episode_count=data['episode_count'],center_to_target_l2_rad=data['center_to_target_l2_rad'])


def main():
    p=argparse.ArgumentParser(description='Offline approach-center preparation, no robot/model')
    p.add_argument('--dataset',required=True);p.add_argument('--skill',choices=['front','multi','right'],required=True)
    p.add_argument('--output',required=True);p.add_argument('--bounds')
    a=p.parse_args();data=build(a.dataset,a.skill,json.loads(Path(a.bounds).read_text()) if a.bounds else None)
    Path(a.output).write_text(json.dumps(data,indent=2));print(a.skill,data['episode_count'],'episodes',data['representative'],'modality',data['modality_screen'])

if __name__=='__main__':main()
