"""Supplement metrics and render selected exact-frame video evidence; read-only sources."""
import json,pickle,csv
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.distance import cdist
from PIL import Image,ImageDraw,ImageFont
import av
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import OUT,DATA,stats,pose_metrics,seq_match

j=json.loads((OUT/'metrics.json').read_text());groups=pickle.load(open(OUT/'groups.pkl','rb'))
ns=groups['normal'];rs=groups['recovery']
j['terminal_tail_2s_both']=[]
for r in rs.values():
 tail=dict(r)
 for key in ['q','xyz','state','action','frames','timestamps']:tail[key]=r[key][-21:]
 j['terminal_tail_2s_both'].append(seq_match(tail,ns))
ref=json.loads((OUT.parents[2]/'configs/deploy/handover_normal_early_resume.json').read_text())
rep=ref['representative'];print('current Normal reference',rep)
nep=int(rep.get('episode',rep.get('episode_index',3)));nf=int(rep.get('frame',rep.get('frame_index',114)))
n=ns[nep];ni=int(np.flatnonzero(n['frames']==nf)[0])
j['current_normal_target']=[dict(recovery_ep=r['episode'],normal_ep=nep,normal_frame=nf,**pose_metrics(r,n,-1,ni)) for r in rs.values()]
j['illustrative_threshold_sensitivity']=[]
for qtol,ptol in [(.15,.05),(.25,.08),(.35,.12)]:
 terminal=[];carry=[]
 for r in rs.values():
  hit_t=hit_c=False
  for n in ns.values():
   dq=np.max(abs(r['q'][:,None,:]-n['q'][None,:,:]),axis=-1)
   dr=cdist(r['xyz'][:,1],n['xyz'][:,1]);dl=cdist(r['xyz'][:,0],n['xyz'][:,0])
   ok=(dq<=qtol)&(dr<=ptol)&(dl<=ptol)
   hit_t=hit_t or bool(ok[-1].any());hit_c=hit_c or bool(ok.any())
  if hit_t:terminal.append(r['episode'])
  if hit_c:carry.append(r['episode'])
 j['illustrative_threshold_sensitivity'].append(dict(max_each_of_14_joints_rad=qtol,max_each_ee_position_m=ptol,terminal_episodes=terminal,any_carry_episodes=carry))
for key in ['terminal_tail_2s_both','current_normal_target']:
 vv=j[key];j['summary'][key]={m:stats([x[m] for x in vv]) for m in vv[0] if m.endswith(('rmse','_m'))}
with (OUT/'per_episode.csv').open('w') as f:
 keys=['recovery_ep','normal_ep','recovery_frames','normal_frames','q_rmse','q_max','left_q_rmse','right_q_rmse','left_xyz_rms_m','right_xyz_rms_m','right_direction_cosine']
 writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
 writer.writerows({k:r[k] for k in keys} for r in j['sequence_2s_both_moving'])

metas={}
for name,path in DATA.items():
 cols=['episode_index']
 for camera in ['head_cam_h','wrist_cam_r']:
  cols += [f'videos/observation.images.{camera}/{x}' for x in ['chunk_index','file_index','from_timestamp']]
 metas[name]={int(r['episode_index']):r for p in path.glob('meta/episodes/**/*.parquet') for r in pq.read_table(p,columns=cols).to_pylist()}

def frame(name,ep,index,camera='head_cam_h'):
 m=metas[name][ep];prefix=f'videos/observation.images.{camera}/'
 path=DATA[name]/f'videos/observation.images.{camera}'/f"chunk-{m[prefix+'chunk_index']:03d}"/f"file-{m[prefix+'file_index']:03d}.mp4"
 target=m[prefix+'from_timestamp']+index/10.
 with av.open(str(path)) as c:
  stream=c.streams.video[0];stream.thread_type='AUTO'
  c.seek(max(0,int(target/float(stream.time_base))),stream=stream,backward=True)
  best=None;error=float('inf')
  for f in c.decode(stream):
   t=float(f.pts*stream.time_base);e=abs(t-target)
   if e<error:best=f.to_image();error=e
   if t>=target:break
  if error>.051:raise ValueError((name,ep,index,target,error))
  return best
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
selected=sorted(j['sequence_2s_both_moving'],key=lambda r:r['q_rmse'])
selected=[selected[0],selected[len(selected)//2]]
j['visually_reviewed_windows']=selected
for pair,tag in zip(selected,['best','median']):
 canvas=Image.new('RGB',(1272,566),'white');d=ImageDraw.Draw(canvas)
 d.text((10,4),f"{tag}: 2-second continuous windows, q RMSE={pair['q_rmse']:.3f} rad",font=font,fill='black')
 for row,name in enumerate(['normal','recovery']):
  ep=pair[name+'_ep'];lo,hi=pair[name+'_frames']
  for col,idx in enumerate([lo,(lo+hi)//2,hi]):
   im=frame(name,ep,idx);im=im.resize((424,240));x=col*424;y=36+row*266
   canvas.paste(im,(x,y));d.text((x+6,y+240),f'{name} ep{ep} frame{idx} t={idx/10:.1f}s',font=small,fill='black')
 canvas.save(OUT/f'{tag}_continuous_windows.jpg')
 # Right wrist confirms bottle-hand relationship at the middle of both windows.
 canvas=Image.new('RGB',(848,266),'white');d=ImageDraw.Draw(canvas)
 for col,name in enumerate(['normal','recovery']):
  ep=pair[name+'_ep'];lo,hi=pair[name+'_frames'];idx=(lo+hi)//2
  canvas.paste(frame(name,ep,idx,'wrist_cam_r').resize((424,240)),(col*424,0))
  d.text((col*424+6,242),f'{name} ep{ep} frame{idx} right wrist',font=small,fill='black')
 canvas.save(OUT/f'{tag}_right_wrist.jpg')
# Terminal state of best example and current Normal target, not temporally aligned.
r=rs[selected[0]['recovery_ep']]
canvas=Image.new('RGB',(1272,270),'white');d=ImageDraw.Draw(canvas)
for col,(name,ep,idx,label) in enumerate([
 ('recovery',r['episode'],r['last'],'Recovery final'),
 ('normal',selected[0]['normal_ep'],selected[0]['normal_frames'][1],'Matched Normal window end'),
 ('normal',nep,nf,'Current Normal resume target')]):
 canvas.paste(frame(name,ep,idx).resize((424,240)),(col*424,0))
 d.text((col*424+5,242),f'{label}: ep{ep} f{idx}',font=small,fill='black')
canvas.save(OUT/'terminal_vs_normal.jpg')
# Standalone scientific artifact, no live inference or browser.
fig,axes=plt.subplots(1,3,figsize=(15,4.2))
best=selected[0];r=rs[best['recovery_ep']];n=ns[best['normal_ep']]
for name,g,rr in [('Normal',n,best['normal_frames']),('Recovery',r,best['recovery_frames'])]:
 ids=np.flatnonzero((g['frames']>=rr[0])&(g['frames']<=rr[1]));p=g['xyz'][ids,1]*100
 axes[0].plot(p[:,0],p[:,2],'-o',ms=2,label=name);axes[0].scatter(p[0,0],p[0,2],s=70,marker='s')
axes[0].set(xlabel='Right EE base x (cm)',ylabel='Right EE base z (cm)',title='Best continuous pair: x-z projection');axes[0].legend();axes[0].grid(alpha=.3)
axes[1].boxplot([[x['q_rmse'] for x in j[k]] for k in ['sequence_2s_both_moving','terminal_to_normal_all','terminal_to_normal_early']],tick_labels=['2s segment','Final / all','Final / early'])
axes[1].set(ylabel='14-joint RMSE (rad)',title='30 Recovery episodes: best Normal matches');axes[1].grid(axis='y',alpha=.3)
axes[2].boxplot([[100*x[key] for x in j['sequence_2s_both_moving']] for key in ['left_xyz_rms_m','right_xyz_rms_m']],tick_labels=['Left EE','Right EE'])
axes[2].set(ylabel='Position RMS difference (cm)',title='Best 2s windows, selected by 14-joint RMSE');axes[2].grid(axis='y',alpha=.3)
fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);fig.savefig(OUT/'comparison.svg');plt.close(fig)
(OUT/'metrics.json').write_text(json.dumps(j,indent=2))
print('Tail and current-target summary:',json.dumps({k:j['summary'][k] for k in ['terminal_tail_2s_both','current_normal_target']},indent=2))
print('Review windows',selected)
