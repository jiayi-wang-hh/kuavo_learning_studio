#!/usr/bin/env python3
"""Compare causal multimodal progress probes, choose using validation episodes only."""
import argparse,json,sys
from pathlib import Path
import joblib,numpy as np,pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,classification_report
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from kuavo_deploy.utils.precontact_entry import fk_positions


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--features',type=Path,required=True);p.add_argument('--stride',type=int,default=5);p.add_argument('--split',type=Path,default=Path('outputs/progress_monitor_baseline_v1/split.json'));p.add_argument('--dataset',type=Path,default=Path('/media/data/training_data/task4_bottle_handover_lerobot_v3.0/lerobot'));p.add_argument('--output',type=Path,default=Path('outputs/progress_monitor_temporal_v1'));args=p.parse_args()
 if args.output.exists() and any(args.output.iterdir()):raise ValueError('Output must be empty')
 spec=json.loads(args.split.read_text());user_examples={0,1,2,7,8,14,15,17,23,30,31,48};urdf=json.loads((ROOT/'configs/deploy/handover_terminal_poses.json').read_text())['urdf']
 groups={}
 for path in sorted((args.dataset/'data').glob('**/*.parquet')):
  for r in pq.read_table(path,columns=['episode_index','frame_index','observation.state']).to_pylist():groups.setdefault(r['episode_index'],[]).append(r)
 data={}
 for part,folder in [('train','train'),('validation','val'),('test','test')]:
  blocks=[]
  for ep in spec['episodes'][part]:
   with np.load(args.features/folder/f'episode_{ep:03d}.npz') as z:
    metadata=json.loads(str(z['metadata_json']));assert metadata['frame_stride']==args.stride and int(z['episode_index'])==ep and str(z['split'])==folder
    valid=z['feature_valid']&z['valid']&~z['overlap']&(z['phase']>=0)&(z['phase']<5);frames=z['frame_index'][valid].astype(int);vision=z['features_vision'][valid].astype(np.float32);y=z['phase'][valid].astype(int)
   rows=sorted(groups[ep],key=lambda x:x['frame_index']);s=np.asarray([r['observation.state'] for r in rows],np.float32)
   if [r['frame_index'] for r in rows]!=list(range(len(rows))) or not np.isfinite(s).all():raise ValueError('Invalid state')
   # Compute causal 0.5 s and 1 s physical changes; start-of-episode history is explicitly marked.
   cache={}
   def pos(i):
    if i not in cache:cache[i]=np.asarray(fk_positions(urdf,np.r_[s[i,:7],s[i,8:15]]),np.float32).reshape(-1)
    return cache[i]
   history=[]
   for t in frames:
    parts=[]
    for lag in (5,10):
     old=max(0,int(t)-lag);parts.extend([s[t]-s[old],pos(int(t))-pos(old),np.array([float(t>=lag)],np.float32)])
    history.append(np.concatenate(parts))
   blocks.append((vision,s[frames],np.asarray(history,np.float32),y,np.full(len(y),ep),frames))
  data[part]=tuple(np.concatenate([b[i] for b in blocks]) for i in range(6))
 variants={'vision':(0,), 'vision_state':(0,1), 'vision_state_history':(0,1,2)}
 results=[];models={}
 for name,columns in variants.items():
  def matrix(part):return np.concatenate([data[part][i] for i in columns],axis=1)
  scaler=StandardScaler().fit(matrix('train'));X=scaler.transform(matrix('train'));yv=data['validation'][3];xv=scaler.transform(matrix('validation'))
  for c,expert_weight in ((.001,1),(.01,1),(.1,1),(1,1),(.01,3),(.1,3),(1,3),(.01,6),(.1,6),(1,6),(.001,0),(.01,0),(.1,0),(1,0)):
   weights=(np.where(np.isin(data['train'][3],[1,2]) & ~np.isin(data['train'][4],list(user_examples)),0.0,1.0) if expert_weight==0 else np.where(np.isin(data['train'][4],list(user_examples)) & np.isin(data['train'][3],[1,2]),expert_weight,1.0))
   clf=LogisticRegression(C=c,class_weight='balanced',max_iter=1500,random_state=42);clf.fit(X,data['train'][3],sample_weight=weights);pred=clf.predict(xv)
   cm=confusion_matrix(yv,pred,labels=range(5));r=classification_report(yv,pred,labels=range(5),output_dict=True,zero_division=0)
   # Prioritize P1/P2 jointly, not P1 at the expense of P2.
   score=(r['1']['f1-score']+r['2']['f1-score'])/2
   row={'name':name,'C':c,'expert_weight':expert_weight,'validation_p1p2_mean_f1':float(score),'validation_macro_f1':float(r['macro avg']['f1-score']),'validation_p1_recall':float(r['1']['recall']),'validation_p2_recall':float(r['2']['recall']),'validation_confusion':cm.tolist()}
   results.append(row);models[(name,c,expert_weight)]=(scaler,clf,columns)
   print(json.dumps(row),flush=True)
 best=max(results,key=lambda r:(r['validation_p1p2_mean_f1'],r['validation_macro_f1']));scaler,clf,columns=models[(best['name'],best['C'],best['expert_weight'])]
 def assess(part):
  x=np.concatenate([data[part][i] for i in columns],axis=1);y=data[part][3];eps=data[part][4];frames=data[part][5];probs=clf.predict_proba(scaler.transform(x));p=clf.classes_[probs.argmax(axis=1)];np.savez_compressed(args.output/(part+'_predictions.npz'),probabilities=probs,truth=y,episode=eps,frame=frames);out={'confusion_matrix':confusion_matrix(y,p,labels=range(5)).tolist(),'classification_report':classification_report(y,p,labels=range(5),target_names=['P0','P1','P2','P3','P4'],zero_division=0,output_dict=True)}
  events=[]
  for ep in sorted(set(eps)):
   keep=eps==ep;ff=frames[keep];yy=y[keep];pp=p[keep];true=np.flatnonzero(yy==2);pred=np.flatnonzero(pp==2)
   if len(true):events.append({'episode':int(ep),'reference_sample_frame':int(ff[true[0]]),'predicted_first_frame':int(ff[pred[0]]) if len(pred) else None,'error_frames':int(ff[pred[0]]-ff[true[0]]) if len(pred) else None})
  out['p2_onsets']=events;return out
 args.output.mkdir(parents=True,exist_ok=False)
 joblib.dump({'scaler':scaler,'classifier':clf,'columns':columns,'name':best['name'],'C':best['C'],'expert_weight':best['expert_weight'],'classes':['P0','P1','P2','P3','P4'],'feature_history':'causal 5,10 frame state and FK differences','urdf':urdf,'split':spec},args.output/'model.joblib')
 (args.output/'results.json').write_text(json.dumps({'selection':'validation mean F1 P1/P2 then macro F1','candidates':results,'selected':best,'validation':assess('validation'),'test_exploratory':assess('test'),'limitations':'draft labels, validation tuned, test previously inspected, no recovery/OOD'},indent=2)+'\n')
 print('selected',json.dumps(best),flush=True)

if __name__=='__main__':main()
