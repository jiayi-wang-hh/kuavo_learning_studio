"""Read-only dataset comparison. No ROS, policy inference, or deployment writes."""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.distance import cdist
from kuavo_deploy.utils.precontact_entry import fk_positions

OUT=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[3]
DATA={
 'normal':Path('/media/data/training_data/task4_bottle_handover_lerobot_v3.0/lerobot'),
 'recovery':Path('/media/data/training_data/task4-a_bottle_handover_failure_lerobot/right_hand_drag_and_pick/lerobot')}
URDF=json.loads((ROOT/'configs/deploy/handover_terminal_poses.json').read_text())['urdf']

def starts(mask,n=3):
    # Debounced starts, including an initially true segment. Index is first frame.
    return [i for i in range(len(mask)-n+1) if mask[i:i+n].all() and (i==0 or not mask[i-1])]

def load(name):
    rows=[]
    for p in sorted(DATA[name].glob('data/**/*.parquet')): rows.extend(pq.read_table(p).to_pylist())
    groups={}
    for ep in sorted({int(r['episode_index']) for r in rows}):
        rr=sorted([r for r in rows if r['episode_index']==ep],key=lambda r:r['frame_index'])
        v=np.array([r['observation.state'] for r in rr]);a=np.array([r['action'] for r in rr])
        q=np.concatenate([v[:,:7],v[:,8:15]],axis=1)
        events=starts((v[:,15]>=.25)&(a[:,15]>=.5))
        cmd_events=starts(a[:,15]>=.5)
        if name=='normal':
            start=events[0]
            lc=next(i for i in starts(a[:,7]>=.5) if i>start)
            origin=np.median(v[max(0,start-2):start+1,:7],axis=0)
            moving=np.max(abs(v[:,:7]-origin),axis=1)>.04
            onset=next(i for i in range(start+1,lc-2) if moving[i:i+3].all())
            end=lc
        else:
            start=next(i for i in events if i>=cmd_events[-1])
            end=len(rr);lc=None;onset=None
        valid=(v[start:end,15]>=.25)&(a[start:end,15]>=.5)&(v[start:end,7]<=.15)&(a[start:end,7]<=.15)
        # Keep only the contiguous, measured right-closed/left-open carry segment.
        bad=np.flatnonzero(~valid)
        if len(bad):end=start+int(bad[0])
        idx=np.arange(start,end)
        xyz=np.array([fk_positions(URDF,q[i]) for i in idx])
        group=dict(episode=ep,first=int(start),last=int(end-1),onset=onset,left_close=lc,
                   grasp_events=events,command_grasp_events=cmd_events,q=q[idx],xyz=xyz,
                   state=v[idx],action=a[idx],frames=np.array([rr[i]['frame_index'] for i in idx]),
                   timestamps=np.array([rr[i]['timestamp'] for i in idx]))
        groups[ep]=group
    return groups

def stats(x):
    a=np.array(x,float)
    return dict(min=float(np.min(a)),p25=float(np.percentile(a,25)),median=float(np.median(a)),p75=float(np.percentile(a,75)),max=float(np.max(a)))

def pose_metrics(r,n,ri,ni):
    d=r['q'][ri]-n['q'][ni];p=r['xyz'][ri]-n['xyz'][ni]
    return dict(q_rmse=float(np.sqrt(np.mean(d*d))),q_max=float(np.max(abs(d))),
                left_q_rmse=float(np.sqrt(np.mean(d[:7]**2))),right_q_rmse=float(np.sqrt(np.mean(d[7:]**2))),
                left_q_max=float(np.max(abs(d[:7]))),right_q_max=float(np.max(abs(d[7:]))),
                left_xyz_m=float(np.linalg.norm(p[0])),right_xyz_m=float(np.linalg.norm(p[1])))

def point_matches(r,ns,ri,early=False,right_only=False):
    best=None
    for n in ns.values():
        allowed=np.ones(len(n['q']),bool)
        if early:allowed=n['frames']<=n['onset']+3
        ni=np.flatnonzero(allowed)
        a=r['q'][ri,7:] if right_only else r['q'][ri]
        b=n['q'][ni,7:] if right_only else n['q'][ni]
        ds=np.mean((b-a)**2,axis=1);j=int(np.argmin(ds));cost=float(ds[j])
        if best is None or cost<best[0]:best=(cost,n,int(ni[j]))
    _,n,ni=best
    return dict(recovery_ep=r['episode'],recovery_frame=int(r['frames'][ri]),normal_ep=n['episode'],
                normal_frame=int(n['frames'][ni]),normal_left_onset=n['onset'],**pose_metrics(r,n,ri,ni))

def seq_metrics(r,n,ri,ni,w):
    d=r['q'][ri:ri+w]-n['q'][ni:ni+w];p=r['xyz'][ri:ri+w]-n['xyz'][ni:ni+w]
    rd=r['xyz'][ri+w-1,1]-r['xyz'][ri,1];nd=n['xyz'][ni+w-1,1]-n['xyz'][ni,1]
    cos=float(rd@nd/(np.linalg.norm(rd)*np.linalg.norm(nd))) if min(np.linalg.norm(rd),np.linalg.norm(nd))>.01 else None
    return dict(recovery_ep=r['episode'],normal_ep=n['episode'],
        recovery_frames=[int(r['frames'][ri]),int(r['frames'][ri+w-1])],normal_frames=[int(n['frames'][ni]),int(n['frames'][ni+w-1])],
        duration_seconds=(w-1)/10,q_rmse=float(np.sqrt(np.mean(d*d))),q_max=float(np.max(abs(d))),
        left_q_rmse=float(np.sqrt(np.mean(d[:,:7]**2))),right_q_rmse=float(np.sqrt(np.mean(d[:,7:]**2))),
        left_xyz_rms_m=float(np.sqrt(np.mean(np.sum(p[:,0]**2,axis=1)))),right_xyz_rms_m=float(np.sqrt(np.mean(np.sum(p[:,1]**2,axis=1)))),
        recovery_right_displacement_m=float(np.linalg.norm(rd)),normal_right_displacement_m=float(np.linalg.norm(nd)),right_direction_cosine=cos)

def seq_match(r,ns,w=21,right_only=False,moving=False):
    best=None
    if len(r['q'])<w:return None
    for n in ns.values():
        if len(n['q'])<w:continue
        qa=r['q'][:,7:] if right_only else r['q'];qb=n['q'][:,7:] if right_only else n['q']
        dm=cdist(qa,qb,'sqeuclidean')/qa.shape[1]
        # Exact aligned-window mean cost, permitting different window start times,
        # but no reordering, duplicate matching, or arbitrary per-frame nearest neighbor.
        cost=np.zeros((len(qa)-w+1,len(qb)-w+1))
        for k in range(w):cost+=dm[k:k+cost.shape[0],k:k+cost.shape[1]]/w
        if moving:
            dr=np.linalg.norm(r['xyz'][w-1:,1]-r['xyz'][:len(qa)-w+1,1],axis=1)
            dn=np.linalg.norm(n['xyz'][w-1:,1]-n['xyz'][:len(qb)-w+1,1],axis=1)
            cost[(dr<.03),:]=np.inf;cost[:,dn<.03]=np.inf
        ri,ni=np.unravel_index(np.argmin(cost),cost.shape);value=float(cost[ri,ni])
        if np.isfinite(value) and (best is None or value<best[0]):best=(value,n,int(ri),int(ni))
    if best is None:return None
    _,n,ri,ni=best
    return seq_metrics(r,n,ri,ni,w)

def analyze():
    groups={k:load(k) for k in DATA};ns=groups['normal'];rs=groups['recovery']
    records={}
    for k,gs in groups.items():
        records[k]=[dict(episode=g['episode'],frame_range=[g['first'],g['last']],
          duration_seconds=float(g['timestamps'][-1]-g['timestamps'][0]),
          left_motion_onset=g['onset'],left_close=g['left_close'],grasp_events=g['grasp_events'],
          command_grasp_events=g['command_grasp_events']) for g in gs.values()]
    result=dict(datasets={k:str(v) for k,v in DATA.items()},method='Measured states; Normal after first sustained right closure before left command closure; Recovery after final commanded closure with measured right closure; all comparisons right closed/left open. Episode/frame indices zero-based. FK end-frame origins in base_link, not bottle TCP. No policy inference.',segments=records)
    for name,ri,early,right in [('terminal_to_normal_all',-1,False,False),('terminal_to_normal_early',-1,True,False),('terminal_right_only',-1,False,True)]:
        result[name]=[point_matches(r,ns,ri,early,right) for r in rs.values()]
    result['sequence_2s_both']=[seq_match(r,ns) for r in rs.values()]
    result['sequence_2s_both_moving']=[seq_match(r,ns,moving=True) for r in rs.values()]
    result['sequence_2s_right_moving']=[seq_match(r,ns,right_only=True,moving=True) for r in rs.values()]
    result['sequence_3s_both_moving']=[seq_match(r,ns,w=31,moving=True) for r in rs.values()]
    result['summary']={}
    for key,val in result.copy().items():
        if not isinstance(val,list):continue
        vv=[x for x in val if x]
        result['summary'][key]=dict(count=len(vv),**{m:stats([x[m] for x in vv]) for m in ['q_rmse','right_q_rmse','left_q_rmse']})
        for m in ['right_xyz_m','left_xyz_m','right_xyz_rms_m','left_xyz_rms_m']:
            if m in vv[0]:result['summary'][key][m]=stats([x[m] for x in vv])
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2))
    import pickle
    with (OUT/'groups.pkl').open('wb') as f:pickle.dump(groups,f)
    print(json.dumps(result['summary'],indent=2))
    print('best moving both-arm windows',sorted(result['sequence_2s_both_moving'],key=lambda x:x['q_rmse'])[:3])

if __name__=='__main__':analyze()
