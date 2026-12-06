"""Offline bottle-entry proposals from measured pregrasp demonstrations; no ROS/model."""
import hashlib
from pathlib import Path
import numpy as np
from .handover_entry import late_window
from .precontact_entry import fk_positions


def proposals(dataset, urdf, count=8, phase=(.45,.65)):
    """Episode-balanced real medoids, clustered using right FK position and joints."""
    import pyarrow.parquet as pq
    from sklearn.cluster import KMeans
    dataset=Path(dataset).resolve();rows=[];sources=[]
    for p in sorted(dataset.glob('data/**/*.parquet')):
        sources.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        rows.extend(pq.read_table(p,columns=['episode_index','frame_index','timestamp','observation.state','action']).to_pylist())
    pool=[];audit=[]
    for ep in sorted({int(r['episode_index']) for r in rows}):
        try:
            selected,bounds=late_window([r for r in rows if r['episode_index']==ep],phase)
            q=np.array([r['observation.state'][:7]+r['observation.state'][8:15] for r in selected])
            row=selected[int(np.argmin(np.sum((q-np.median(q,axis=0))**2,axis=1)))]
            target=row['observation.state'][:7]+row['observation.state'][8:15]
            pool.append(dict(episode=ep,frame=int(row['frame_index']),timestamp=float(row['timestamp']),target=target,
                right_xyz=list(map(float,fk_positions(urdf,target)[1])),approach_phase=row['approach_phase'],**bounds))
            audit.append(dict(episode=ep,included=True,frames=[int(r['frame_index']) for r in selected],**bounds))
        except ValueError as exc:audit.append(dict(episode=ep,included=False,reason=str(exc)))
    if len(pool)<count:raise ValueError('Not enough open, first-pregrasp episodes')
    xyz=np.array([r['right_xyz'] for r in pool]);q=np.array([r['target'][7:] for r in pool])
    def standardize(v,floor):
        center=np.median(v,axis=0);scale=np.maximum(np.median(abs(v-center),axis=0)*1.4826,floor)
        return (v-center)/scale/np.sqrt(v.shape[1])
    features=np.c_[standardize(xyz,.03),standardize(q,.05)]
    fit=KMeans(n_clusters=count,n_init=20,random_state=42).fit(features)
    chosen=[]
    for cluster in range(count):
        ids=np.flatnonzero(fit.labels_==cluster)
        i=int(ids[np.argmin(np.sum((features[ids]-fit.cluster_centers_[cluster])**2,axis=1))])
        chosen.append(dict(pool[i],cluster_episode_count=len(ids)))
    chosen.sort(key=lambda r:(r['right_xyz'][1],r['right_xyz'][0]))
    for i,r in enumerate(chosen):r['id']=chr(65+i)
    return dict(skill='fallen',operating_arm='right',status='pending_visual_review',dataset=str(dataset),sources=sources,
        method='One measured medoid per eligible episode in first approach45-65% joint arc;8 clusters with equal FK/joint feature blocks; real medoid nearest each cluster center. No synthetic pose.',
        phase_range=list(phase),episode_count=len(pool),episodes=audit,frames=chosen,
        limitations='Open command/feedback is not proof of no contact. FK points are end-frame origins, not grasp TCPs. Candidates require head and both-wrist review; no collision/path or policy validation.')
