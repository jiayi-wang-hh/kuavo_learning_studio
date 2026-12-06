#!/usr/bin/env python3
"""Measure sampled phase-onset errors relative to draft segment labels."""
import argparse,json
from pathlib import Path
import joblib,numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True,type=Path);p.add_argument('--features',required=True,type=Path);p.add_argument('--split',required=True,type=Path);p.add_argument('--format',choices=['resnet','lingbot'],required=True);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
 model=joblib.load(a.model);spec=json.loads(a.split.read_text());out={}
 for part in ('validation','test'):
  events=[]
  for ep in spec['episodes'][part]:
   if a.format=='resnet':
    path=a.features/('episode_%06d.npz'%ep)
    with np.load(path) as z:
     mask=z['labels']>=0; frames=z['frame'][mask];truth=z['labels'][mask];x=np.concatenate([z['visual'][mask],z['state'][mask]],axis=1) if model['kind']=='vision_state' else z['state'][mask]
   else:
    path=a.features/('val' if part=='validation' else 'test')/('episode_%03d.npz'%ep)
    with np.load(path) as z:
     mask=z['feature_valid']&z['valid']&~z['overlap']&(z['phase']>=0)&(z['phase']<5);frames=z['frame_index'][mask];truth=z['phase'][mask];x=z['features_vision'][mask].astype(np.float32)
   pred=model['classifier'].predict(model['scaler'].transform(x))
   for phase in range(1,5):
    t=np.flatnonzero(truth==phase);v=np.flatnonzero(pred==phase)
    if len(t):
     first=int(frames[v[0]]) if len(v) else None;reference=int(frames[t[0]])
     events.append({'episode':ep,'phase':'P'+str(phase),'reference_sample_frame':reference,'first_predicted_frame':first,'error_frames':None if first is None else first-reference})
  out[part]={'events':events,'description':'First sampled frame assigned to each class vs first sampled draft label; not a stable online transition and not ground truth.',
   'summary':{f'P{i}':{'median_absolute_error_frames':float(np.median([abs(x['error_frames']) for x in events if x['phase']==f'P{i}' and x['error_frames'] is not None])) if any(x['phase']==f'P{i}' and x['error_frames'] is not None for x in events) else None,'missed':sum(x['phase']==f'P{i}' and x['error_frames'] is None for x in events)} for i in range(1,5)}}
 a.output.write_text(json.dumps(out,indent=2)+'\n');print('Saved',a.output)
if __name__=='__main__':main()
