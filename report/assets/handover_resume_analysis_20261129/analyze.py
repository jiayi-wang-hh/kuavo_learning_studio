"""Compare Recovery final grasp phase and nominal semantic handover windows; offline only."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from kuavo_deploy.utils.precontact_entry import fk_positions
N=Path('/media/data/training_data/task4_bottle_handover_lerobot_v3.0/lerobot');R=Path('/media/data/training_data/task4-a_bottle_handover_failure_lerobot/right_hand_drag_and_pick/lerobot')
URDF=json.loads((ROOT/'configs/deploy/handover_terminal_poses.json').read_text())['urdf']
def load(root):
 rows=[]
 for p in sorted((root/'data').glob('**/*.parquet')):rows.extend(pq.read_table(p,columns=['episode_index','frame_index','observation.state','action']).to_pylist())
 groups={}
 for r in rows:groups.setdefault(int(r['episode_index']),[]).append(r)
 return {e:sorted(g,key=lambda x:x['frame_index']) for e,g in groups.items()}
def q(row):v=row['observation.state'];return np.r_[v[:7],v[8:15]].astype(float)
def fk(row):return np.asarray(fk_positions(URDF,q(row)))
def steady(mask,start,count=3):return next((i for i in range(start,len(mask)-count+1) if all(mask[i:i+count])),None)
def stats(x):return {'min':float(np.min(x)),'median':float(np.median(x)),'max':float(np.max(x))}
n,r=load(N),load(R);c=[]
for ep,rows in n.items():
 if ep in (35,37):continue
 doc=json.loads((ROOT/f'outputs/handover_progress_five_phase_v5/episode_{ep:06d}.json').read_text());s=doc['segments'];p1=next((x for x in s if x['label']=='P1'),None);p2=next((x for x in s if x['label']=='P2'),None)
 if p1 is None or p2 is None:continue
 # restrict to late P1 and first four seconds of P2, before left closing begins
 for i in range(max(p1['start'],p1['end']-29),min(p2['end'],p2['start']+39)+1):
  row=rows[i];v=row['observation.state'];a=row['action']
  if v[15]>=.25 and a[15]>=.5 and v[7]<=.15 and a[7]<=.15:c.append({'episode':ep,'frame':i,'phase':'P1' if i<=p1['end'] else 'P2','p2_start':p2['start'],'row':row})
C=np.array([q(x['row']) for x in c]);print('normal candidates',len(c),flush=True)
records=[]
for ep,rows in sorted(r.items()):
 s=np.asarray([x['observation.state'] for x in rows]);a=np.asarray([x['action'] for x in rows]);closed=(s[:,15]>=.25)&(a[:,15]>=.5); starts=[i for i in range(len(rows)-2) if all(closed[i:i+3]) and (i==0 or not closed[i-1])];start=starts[-1] if starts else None
 if start is None or not all(closed[-3:]):records.append({'recovery_episode':ep,'skip':'no final sustained closure','starts':starts});continue
 # terminal and a small terminal window, not arbitrary recovery mid-trajectory.
 terminal=len(rows)-1; early=max(start,terminal-19);best=None
 for i in range(early,terminal+1):
  if not closed[i]:continue
  d=np.mean((C-q(rows[i]))**2,axis=1);j=int(np.argmin(d)); score=float(d[j]);
  if best is None or score<best[0]:best=(score,i,j)
 def pack(i,j):
  item=c[j];d=q(rows[i])-q(item['row']);delta=fk(rows[i])-fk(item['row']);return {'recovery_frame':i,'normal_episode':item['episode'],'normal_frame':item['frame'],'normal_phase':item['phase'],'normal_p2_start':item['p2_start'],'joint_rmse_rad':float(np.sqrt(np.mean(d*d))),'max_joint_rad':float(np.max(np.abs(d))),'left_ee_m':float(np.linalg.norm(delta[0])),'right_ee_m':float(np.linalg.norm(delta[1])),'recovery_right_gripper':float(s[i,15]),'normal_right_gripper':float(item['row']['observation.state'][15])}
 d=np.mean((C-q(rows[terminal]))**2,axis=1);j=int(np.argmin(d));records.append({'recovery_episode':ep,'final_grasp_start':start,'end':terminal,'terminal':pack(terminal,j),'final2sec_best':pack(best[1],best[2])})
print('records',len(records),'skipped',sum('skip' in x for x in records),flush=True)
for key in ('terminal','final2sec_best'):
 arr=[x[key] for x in records if key in x];print(key,'rmse',stats([x['joint_rmse_rad'] for x in arr]),'left',stats([x['left_ee_m'] for x in arr]),'right',stats([x['right_ee_m'] for x in arr]),'P2',sum(x['normal_phase']=='P2' for x in arr),flush=True)
for ep in (0,11,16,17,18,22,25,29):
 print(json.dumps(records[ep]),flush=True)
path=Path(__file__).parent/'results.json';path.write_text(json.dumps({'note':'Candidates late P1 and first 40 P2 frames with right closed and left open (feedback+command). Normal labels drafts; per episode final recovery held segment not actual live success. Nearest 14 joint RMSE, not collision or bottle geometry.', 'normal_candidate_count':len(c),'records':records},indent=2)+'\n')
