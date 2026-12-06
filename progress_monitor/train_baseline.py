#!/usr/bin/env python3
"""Reproducible frozen ResNet18 + robot-state progress baseline; offline only."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import annotate_handover_progress as ann

LABELS = ['P0', 'P1', 'P2', 'P3', 'P4']
CAMERAS = ann.CAMERAS


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()


def decode(root, info, ep, camera, stride):
    prefix='videos/'+camera+'/'
    path=root/info['video_path'].format(video_key=camera,chunk_index=ep[prefix+'chunk_index'],file_index=ep[prefix+'file_index'])
    fps=float(info['fps']); start=float(ep[prefix+'from_timestamp']); length=int(ep['length'])
    cmd=['ffmpeg','-v','error','-threads','1','-c:v','libaom-av1','-ss',str(start),'-i',str(path),
         '-t',str(length/fps),'-vf',f'select=not(mod(n\\,{stride})),scale=224:224',
         '-vsync','0','-pix_fmt','rgb24','-f','rawvideo','-']
    result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace'))
    pixels=np.frombuffer(result.stdout,dtype=np.uint8)
    count=(length+stride-1)//stride
    if pixels.size!=count*224*224*3:raise ValueError('Decoded %d frames; expected %d: %s'%(pixels.size//(224*224*3),count,path))
    return pixels.reshape(count,224,224,3)


def features(images, model, device, batch):
    result=[]
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    with torch.inference_mode():
        for i in range(0,len(images),batch):
            x=torch.from_numpy(images[i:i+batch].copy()).permute(0,3,1,2).to(device).float()/255
            result.append(model((x-mean)/std).flatten(1).cpu().numpy())
    return np.concatenate(result)


def metrics(y, pred):
    return {'confusion_matrix':confusion_matrix(y,pred,labels=list(range(5))).tolist(),
            'classification_report':classification_report(y,pred,labels=list(range(5)),target_names=LABELS,zero_division=0,output_dict=True)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default=ann.DEFAULT_DATASET)
    p.add_argument('--annotations',default='outputs/handover_progress_five_phase_v5')
    p.add_argument('--output',default='outputs/progress_monitor_baseline_v1')
    p.add_argument('--weights',default='/home/kuavo/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')
    p.add_argument('--stride',type=int,default=10)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--batch-size',type=int,default=32)
    args=p.parse_args()
    if args.stride<1 or args.batch_size<1:p.error('stride and batch-size must be positive')
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA not available')
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    ann.LABEL_SCHEME='handover_five_phase_motion_v5';ann.LABELS=tuple(LABELS)+('Unknown',)
    d=ann.Dataset(args.dataset,args.annotations)
    manifest=json.loads((Path(args.annotations)/'progress_training_manifest.json').read_text())
    if manifest['dataset_identity']!=d.identity or manifest['label_scheme']!=ann.LABEL_SCHEME:raise ValueError('Training manifest identity mismatch')
    excluded=set(manifest['excluded_episode_indices']);eligible=sorted(manifest['included_episode_indices'])
    if set(eligible)&excluded or set(eligible)|excluded!=set(d.episodes):raise ValueError('Invalid training manifest')
    docs={ep:d.get(ep) for ep in eligible}
    if any(docs[e].get('progress_training_excluded') for e in eligible):raise ValueError('Excluded episode in eligible list')
    rng=np.random.RandomState(args.seed);permutation=rng.permutation(eligible).tolist()
    # Deterministic episode-level split. 35/37 excluded from all progress model subsets.
    split={'train':sorted(permutation[:33]),'validation':sorted(permutation[33:41]),'test':sorted(permutation[41:])}
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    descriptor={'seed':args.seed,'stride':args.stride,'episodes':split,'excluded':sorted(excluded),
                'dataset_identity':d.identity,'annotation_hashes':{str(e):sha(d.annotation_path(e)) for e in eligible},
                'weights_sha256':sha(args.weights),'classes':LABELS,'label_scheme':ann.LABEL_SCHEME,
                'note':'Draft candidate labels; randomized episode split, not a held-out collection day. Unknown segments omitted.'}
    descriptor_path=output/'split.json'
    if descriptor_path.exists() and json.loads(descriptor_path.read_text())!=descriptor:
        raise ValueError('Existing output has different data/split/weights; choose another output directory')
    descriptor_path.write_text(json.dumps(descriptor,indent=2)+'\n')
    groups={}
    for path in sorted((d.root/'data').glob('**/*.parquet')):
        for r in pq.read_table(path,columns=['episode_index','frame_index','observation.state']).to_pylist():
            if r['episode_index'] in docs:groups.setdefault(r['episode_index'],[]).append(r)
    model=resnet18(weights=None);model.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True));model.fc=torch.nn.Identity();model.eval().to(args.device)
    cache=output/'features';cache.mkdir(exist_ok=True)
    for ep in eligible:
        target=cache/('episode_%06d.npz'%ep)
        if target.exists():continue
        rows=sorted(groups[ep],key=lambda r:r['frame_index']);length=int(d.episodes[ep]['length'])
        if [r['frame_index'] for r in rows]!=list(range(length)):raise ValueError('Invalid frame indices')
        all_labels=np.full(length,-1,dtype=np.int64)
        for seg in docs[ep]['segments']:
            if seg['label'] in LABELS:all_labels[seg['start']:seg['end']+1]=LABELS.index(seg['label'])
        indices=np.arange(0,length,args.stride)
        state=np.array([r['observation.state'] for r in rows],dtype=np.float32)[indices]
        if state.shape!=(len(indices),16) or not np.isfinite(state).all():raise ValueError('Invalid states')
        visual=[]
        for cam in CAMERAS:
            visual.append(features(decode(d.root,d.info,d.episodes[ep],cam,args.stride),model,args.device,args.batch_size))
        temp=target.with_suffix('.tmp.npz')
        np.savez_compressed(temp,frame=indices,state=state,visual=np.concatenate(visual,axis=1),labels=all_labels[indices])
        os.replace(temp,target)
        print('features',ep,'/',len(eligible),flush=True)
    data={}
    for part,eps in split.items():
        blocks=[]
        for ep in eps:
            with np.load(cache/('episode_%06d.npz'%ep)) as v:
                keep=v['labels']>=0
                blocks.append((np.concatenate([v['visual'][keep],v['state'][keep]],axis=1),v['state'][keep],v['labels'][keep],np.full(keep.sum(),ep),v['frame'][keep]))
        data[part]=tuple(np.concatenate([b[i] for b in blocks]) for i in range(5))
        if not len(data[part][2]):raise ValueError('Empty split '+part)
    results={}
    for kind,index in [('state',1),('vision_state',0)]:
        x,y=data['train'][index],data['train'][2]; scaler=StandardScaler();x=scaler.fit_transform(x)
        clf=LogisticRegression(class_weight='balanced',max_iter=1000,random_state=args.seed,C=.1)
        clf.fit(x,y)
        if list(clf.classes_)!=list(range(5)):raise ValueError('Training split is missing classes')
        entry={}
        for part in ('validation','test'):
            xx=data[part][index];yy=data[part][2];prob=clf.predict_proba(scaler.transform(xx));pred=prob.argmax(axis=1)
            entry[part]=metrics(yy,pred)
            entry[part]['sample_count']=len(yy)
            entry[part]['episode_ids']=split[part]
            entry[part]['high_confidence_errors_at_0_9']=int(((prob.max(axis=1)>=.9)&(pred!=yy)).sum())
        # Diagnostic threshold only; normal validation data do not calibrate OOD detection.
        vp=clf.predict_proba(scaler.transform(data['validation'][index])); vy=data['validation'][2]
        candidates=[]
        for t in np.arange(.5,1.001,.01):
            accept=vp.max(axis=1)>=t
            if accept.sum() and (vp.argmax(axis=1)[accept]==vy[accept]).mean()>=.95:candidates.append(float(t))
        threshold=min(candidates) if candidates else None
        entry['validation_threshold_for_95pct_accepted_accuracy']=threshold
        if threshold is not None:
            tp=clf.predict_proba(scaler.transform(data['test'][index]));ty=data['test'][2];mask=tp.max(axis=1)>=threshold
            entry['test']['selective_coverage']=float(mask.mean())
            entry['test']['selective_accuracy']=float((tp.argmax(axis=1)[mask]==ty[mask]).mean()) if mask.any() else None
        joblib.dump({'scaler':scaler,'classifier':clf,'kind':kind,'classes':LABELS,'threshold':threshold,'split':descriptor},output/(kind+'.joblib'))
        results[kind]=entry
    (output/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
    print('Finished',output,flush=True)

if __name__=='__main__':main()
