"""Offline, episode-balanced bottle precontact distribution. No ROS or actuator calls."""
import hashlib
import json
from pathlib import Path
import numpy as np

SAMPLING=dict(count=5,seed=42,left_min_z=.1,right_min_z=.15,pool_size=256,
              selection='right_xyz_cluster_medoids',min_distance_m=.04,min_projection_pixels=18.)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit(q, episodes):
    q=np.asarray(q,float); episodes=np.asarray(episodes)
    if q.ndim!=2 or q.shape[1]!=14 or not len(q) or len(q)!=len(episodes) or not np.isfinite(q).all():
        raise ValueError('Invalid entry distribution samples')
    unique,counts=np.unique(episodes,return_counts=True)
    weights=np.array([1/(len(unique)*counts[np.searchsorted(unique,e)]) for e in episodes])
    mu=weights@q; centered=q-mu
    covariance=(centered*weights[:,None]).T@centered
    floor=max(float(np.linalg.eigvalsh(covariance).max())*1e-6,1e-10)
    covariance=.95*covariance+.05*np.diag(np.diag(covariance))+floor*np.eye(14)
    inverse=np.linalg.inv(covariance)
    distances=np.einsum('ni,ij,nj->n',centered,inverse,centered)
    order=np.argsort(distances)
    index=min(np.searchsorted(np.cumsum(weights[order]),.95),len(order)-1)
    return dict(mu=mu.tolist(),covariance=covariance.tolist(),delta95_mahal_sq=max(float(distances[order[index]]),1e-9))


def build(dataset, annotation_file):
    import pyarrow.parquet as pq
    dataset=Path(dataset).resolve(); annotation_file=Path(annotation_file).resolve()
    review=json.loads(annotation_file.read_text())
    if (Path(review['dataset']).resolve()!=dataset or review.get('fps')!=10 or
            review.get('window')!=dict(relative_start=-30,relative_stop_exclusive=-10,
                                     include_partial_windows=True,episode_equal_weight=True)):
        raise ValueError('Require reviewed precontact g-30:g-10 window at 10Hz')
    files=sorted(dataset.glob('data/**/*.parquet'))
    if not files:raise ValueError('Missing entry dataset')
    rows=pq.read_table(files,columns=['episode_index','frame_index','observation.state']).to_pylist()
    names=json.loads((dataset/'meta/info.json').read_text())['features']['observation.state']['names']
    if isinstance(names,dict):names=names['state_names']
    expected=[f'zarm_{side}{i}_link' for side in ('l','r') for i in range(1,8)]
    indices=[names.index(name) for name in expected]
    selected=[]; episodes=[]; frames={}; annotations=review['annotations']
    ids=[int(a['episode']) for a in annotations]
    if len(ids)!=len(set(ids)) or set(ids)!={int(r['episode_index']) for r in rows}:
        raise ValueError('Annotations must cover every episode exactly once')
    for item in annotations:
        ep=int(item['episode']); g=int(item['anchor_frame'])
        if item.get('status')!='confirmed' or item.get('last_clear_frame')!=g or g<11:
            raise ValueError('Require confirmed last-clear precontact annotation')
        window=list(range(max(0,g-30),g-10))
        group=sorted((r for r in rows if int(r['episode_index'])==ep and int(r['frame_index']) in window),key=lambda r:r['frame_index'])
        if [int(r['frame_index']) for r in group]!=window:raise ValueError('Incomplete/duplicate precontact window')
        frames[str(ep)]=window
        selected.extend(np.asarray(r['observation.state'],float)[indices] for r in group)
        episodes.extend([ep]*len(group))
    return dict(schema=3,skill='fallen',operating_arm='right',unit='radians',dataset=str(dataset),
        sources=[dict(path=str(p),sha256=sha(p)) for p in files],
        info_sha256=sha(dataset/'meta/info.json'),joint_names=expected,
        review_file=str(annotation_file),review_sha256=sha(annotation_file),
        method='Human-marked last-clear precontact g; [max(0,g-30),g-10) at 10Hz; episode-balanced full14 joint ellipsoid; shrinkage .05; empirical95 squared Mahalanobis support.',
        selected_frames=frames,total_selected=len(selected),episode_count=len(ids),
        sampling=dict(SAMPLING),
        limitations='Imported human contact annotations from the same SHA-verified dataset, not a new review by this operator. Synthetic joint candidates are training-support estimates, not demonstrated exact poses, calibrated TCPs or collision certificates. Gripper values are not fitted; live right-open feedback is checked separately.',
        **fit(selected,episodes))


def fingerprint(bank):
    # Exclude the review hash to allow the review to bind the complete bank.
    payload={key:value for key,value in bank.items() if key!='review_sha256'}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def validate(bank):
    review=Path(bank.get('review_file','missing'))
    if not review.is_file() or sha(review)!=bank.get('review_sha256'):
        raise ValueError('Modified entry contact annotations')
    annotations=json.loads(review.read_text())
    if annotations.get('distribution_sha256')!=fingerprint(bank):
        raise ValueError('Entry distribution differs from annotated numerical contract')
    if (bank.get('schema')!=3 or bank.get('skill')!='fallen' or bank.get('operating_arm')!='right' or
            bank.get('unit')!='radians' or not bank.get('sources') or
            bank.get('sampling')!=SAMPLING):
        raise ValueError('Invalid precontact distribution contract')
    for source in bank['sources']:
        if not Path(source['path']).is_file() or sha(source['path'])!=source['sha256']:
            raise ValueError('Modified entry distribution dataset')
    if sha(Path(bank['dataset'])/'meta/info.json')!=bank['info_sha256']:
        raise ValueError('Modified entry dataset joint metadata')


def project_pool(rows, calibration):
    """Use actual red-dot positions, not displaced letter labels, for spacing."""
    import cv2
    transform=np.asarray(calibration['base_from_color'],float)
    if (transform.shape!=(4,4) or not np.isfinite(transform).all() or
            not np.allclose(transform[3],[0,0,0,1]) or
            not np.allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3),atol=1e-5)):
        raise ValueError('Invalid camera transform')
    xyz=np.array([r['right_xyz'] for r in rows]);camera=np.linalg.inv(transform)
    points=(np.c_[xyz,np.ones(len(xyz))]@camera.T)[:,:3]
    pixels=cv2.projectPoints(points.reshape(-1,1,3),np.zeros(3),np.zeros(3),
        np.asarray(calibration['K'],float).reshape(3,3),np.asarray(calibration['D'],float))[0].reshape(-1,2)
    return [dict(row,projection_pixel=pixel.tolist()) for row,pixel,point in zip(rows,pixels,points)
            if point[2]>0 and np.isfinite(pixel).all() and
            0<=pixel[0]<calibration['width'] and 0<=pixel[1]<calibration['height']]


def spatial_representatives(rows, count, min_distance_m, min_projection_pixels=None):
    """Cluster FK positions, then choose separated real pool members near each center."""
    import itertools
    if type(count) is not int or not 2<=count<=5:raise ValueError('Entry representative count must be2..5')
    if len(rows)<count:raise ValueError('Insufficient visible entry pool')
    xyz=np.array([r['right_xyz'] for r in rows],float)
    if xyz.shape!=(len(rows),3) or not np.isfinite(xyz).all():raise ValueError('Invalid entry pool positions')
    distances=np.linalg.norm(xyz[:,None]-xyz[None,:],axis=2)
    pixel_distances=None
    if min_projection_pixels is not None:
        pixels=np.array([r['projection_pixel'] for r in rows],float)
        if pixels.shape!=(len(rows),2) or not np.isfinite(pixels).all():raise ValueError('Invalid entry pool projections')
        pixel_distances=np.linalg.norm(pixels[:,None]-pixels[None,:],axis=2)
    # Farthest-point initialization only. Lloyd centers represent dense regions,
    # rather than choosing the extreme endpoints as the actual entry targets.
    seeds=[int(np.argmin([r['mahal_sq'] for r in rows]))]
    while len(seeds)<count:
        score=distances[:,seeds].min(axis=1);score[seeds]=-1.
        index=int(np.argmax(score))
        if score[index]<=1e-8:raise ValueError('Insufficient distinct entry positions')
        seeds.append(index)
    centers=xyz[seeds].copy()
    for _ in range(60):
        labels=np.argmin(np.sum((xyz[:,None]-centers[None,:])**2,axis=2),axis=1)
        if len(set(labels))!=count:raise ValueError('Empty spatial entry cluster')
        updated=np.array([xyz[labels==i].mean(axis=0) for i in range(count)])
        converged=float(abs(updated-centers).max())<1e-8
        centers=updated
        if converged:break
    ranked=[sorted(np.flatnonzero(labels==i),key=lambda j:float(np.sum((xyz[j]-centers[i])**2))) for i in range(count)]
    chosen=None;best_cost=float('inf')
    # At five clusters there are at most120 orders. Trying them avoids an early
    # representative unnecessarily blocking a nearby cluster's valid choices.
    for order in itertools.permutations(range(count)):
        ids=[];cost=0.
        for cluster in order:
            available=[i for i in ranked[cluster] if all(distances[i,j]>=min_distance_m and
                (pixel_distances is None or pixel_distances[i,j]>=min_projection_pixels) for j in ids)]
            if not available:break
            index=int(available[0]);ids.append(index)
            cost+=float(np.sum((xyz[index]-centers[cluster])**2))
        if len(ids)==count and cost<best_cost:chosen=ids;best_cost=cost
    if chosen is None:raise ValueError('Insufficient spatially separated entry candidates; no spacing fallback')
    chosen.sort(key=lambda i:tuple(xyz[i,[1,0,2]]))
    selected=[dict(rows[index],id=chr(65+i),pool_index=index,spatial_cluster=int(labels[index]),
                   cluster_size=int(np.sum(labels==labels[index]))) for i,index in enumerate(chosen)]
    pairwise=[]
    for i in range(count):
        for j in range(i+1,count):
            a,b=chosen[i],chosen[j]
            pairwise.append(dict(ids=[selected[i]['id'],selected[j]['id']],distance_m=float(distances[a,b]),
                projection_pixels=None if pixel_distances is None else float(pixel_distances[a,b])))
    return selected,dict(method='right-EEF spatial clustering, separated nearest-center pool members; full sampled14-joint targets retained',
        eligible_pool_size=len(rows),min_distance_m=min(p['distance_m'] for p in pairwise),
        min_projection_pixels=None if pixel_distances is None else min(p['projection_pixels'] for p in pairwise),
        pairwise=pairwise)


def candidates(bank, urdf, lower, upper, calibration=None):
    from .precontact_entry import fk_positions
    mu=np.asarray(bank['mu'],float); covariance=np.asarray(bank['covariance'],float)
    if mu.shape!=(14,) or covariance.shape!=(14,14) or not np.isfinite([mu]).all() or not np.isfinite(covariance).all() or not np.allclose(covariance,covariance.T):
        raise ValueError('Invalid entry covariance')
    eigen,vectors=np.linalg.eigh(covariance)
    if eigen.min()<=0:raise ValueError('Entry covariance must be positive definite')
    factor=vectors@np.diag(np.sqrt(eigen)); inverse=(vectors/eigen)@vectors.T
    lower=np.asarray(lower,float); upper=np.asarray(upper,float)
    if lower.shape!=(14,) or upper.shape!=(14,) or not np.isfinite([lower,upper]).all() or np.any(lower>=upper):
        raise ValueError('Invalid entry joint limits')
    cfg=bank['sampling']; rng=np.random.default_rng(cfg['seed']); rows=[]
    def accept(q):
        if np.any(q<lower) or np.any(q>upper):return
        left,right=fk_positions(urdf,q)
        if left[2]<cfg['left_min_z'] or right[2]<cfg['right_min_z']:return
        if any(np.max(abs(q-np.asarray(r['target'])))<1e-8 for r in rows):return
        d=q-mu
        rows.append(dict(target=q.tolist(),source='episode-balanced precontact ellipsoid',mahal_sq=float(d@inverse@d),
                         left_xyz=np.asarray(left).tolist(),right_xyz=np.asarray(right).tolist()))
    accept(mu)
    for _ in range(200):
        if len(rows)==cfg['pool_size']:break
        for q in mu+rng.normal(size=(128,14))@factor.T:
            if len(rows)==cfg['pool_size']:break
            d=q-mu
            if float(d@inverse@d)<=bank['delta95_mahal_sq']:accept(q)
    if len(rows)!=cfg['pool_size']:raise ValueError('Insufficient entry pool under joint/height bounds')
    if calibration is not None:rows=project_pool(rows,calibration)
    selected,audit=spatial_representatives(rows,cfg['count'],cfg['min_distance_m'],
        cfg['min_projection_pixels'] if calibration is not None else None)
    return dict(bank,candidates=selected,candidate_spacing=audit)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True);p.add_argument('--annotations',required=True);p.add_argument('--output',required=True)
    a=p.parse_args(); result=build(a.dataset,a.annotations)
    # Write a separate output-specific numerical contract; never edit the source
    # human annotations. Live validation needs JSON and hashes, not PyArrow.
    contract=Path(a.output).with_name(Path(a.output).stem+'_review.json').resolve()
    if contract==Path(a.annotations).resolve():raise ValueError('Output review must differ from source annotations')
    review=json.loads(Path(a.annotations).read_text());review.pop('distribution_sha256',None)
    result['review_file']=str(contract)
    review['distribution_sha256']=fingerprint(result)
    contract.write_text(json.dumps(review,indent=2,allow_nan=False)+'\n')
    result['review_sha256']=sha(contract)
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(f"{result['episode_count']} episodes, {result['total_selected']} precontact frames -> {a.output}")
