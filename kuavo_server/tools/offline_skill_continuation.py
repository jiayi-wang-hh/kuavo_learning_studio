#!/usr/bin/env python3
"""Two offline experiments reusing offline_action_agreement. Never sends controls.

A: Normal demonstration buffer + progress-constrained historical retrieval.
B: Normal VLA on actual last Recovery frames + passive progress observation.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from kuavo_server.tools.offline_action_agreement import (
    ROOT, MODEL, GROUPS, configuration, digest, load_offline_policy,
    open_offline_dataset, offline_observation, write_csv,
)

NORMAL_DATA = Path('/media/data/training_data/task3_package_pick_place_pack_flip_lerobot/lerobot')
ANCHORS = Path('/media/data/jiayi/dataset/package_normal_anchors_v1_5_named')
PROBE = Path('/media/data/jiayi/outputs/lingbot_progress_pilot/full_probes/vision_unweighted/best.pt')
PHASES = ['P1', 'P2', 'P2a', 'P2b', 'P3', 'P4']
# Failure-stage neighborhoods are hypotheses, not timestamp-aligned paired recordings.
ANCHOR_IDS = {'multi': ['A2'], 'front': ['A2'], 'right': ['A2a', 'A2b', 'A3']}
ARMS, GRIP = GROUPS['arms'], GROUPS['grippers']


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def episode_rows(root):
    """Physical data only; avoid video decoding for historical demonstration actions."""
    import pandas as pd
    files = sorted(Path(root).glob('data/**/*.parquet'))
    if not files: raise FileNotFoundError(f'No data parquet: {root}')
    cols = ['episode_index', 'frame_index', 'timestamp', 'observation.state', 'action']
    table = pd.concat([pd.read_parquet(p, columns=cols) for p in files], ignore_index=True)
    for ep, df in table.groupby('episode_index', sort=True):
        df = df.sort_values('frame_index')
        frame = df.frame_index.to_numpy()
        if not np.array_equal(frame, np.arange(len(frame))): raise ValueError(f'Noncontiguous episode {ep}')
        yield int(ep), np.stack(df['observation.state']).astype(np.float32), np.stack(df.action).astype(np.float32), df.timestamp.to_numpy(), frame


def full_chunk_indices(length, horizon, stride):
    if min(horizon, stride) < 1: raise ValueError('positive horizon/stride required')
    return np.arange(0, max(0, length-horizon+1), stride, dtype=int)


def annotate_anchors(path, state, timestamps, selected):
    """Verify anchor state/time against source; preserve ambiguous weak phase labels."""
    n = len(state)
    phase = np.full(n, -1, np.int16); counts = np.zeros(n, int)
    cycle = np.full(n, -1, np.int16); cycle_progress = np.full(n, np.nan, np.float32)
    nearest = {s: (np.full(len(selected), np.inf), np.full(len(selected), '', dtype='U4'), np.full(len(selected), -1)) for s in ANCHOR_IDS}
    if not path.exists():
        return phase[selected], cycle[selected], cycle_progress[selected], nearest, False
    doc = json.loads(path.read_text())
    if int(doc['n_frames']) != n: raise ValueError(f'Anchor length mismatch {path}')
    for item in doc['cycles']:
        anchors = item['anchors']; cid = int(item['cycle_index'])
        by_id = {a['id']: a for a in anchors}
        for a in anchors:
            i = int(a['frame_index'])
            if not 0 <= i < n: raise ValueError('Anchor outside episode')
            if not np.allclose(state[i], a['observation_state'], atol=2e-6, rtol=0): raise ValueError(f'Anchor state mismatch {path}, {i}')
            if abs(timestamps[i]-a['timestamp_s']) > .002: raise ValueError('Anchor timestamp mismatch')
        for seg in item.get('process_segments', []):
            name = seg['name'].split('_')[0]
            if name not in PHASES: continue
            lo, hi = int(seg['start_frame']), int(seg['end_frame'])
            phase[lo:hi] = PHASES.index(name); counts[lo:hi] += 1
            cycle[lo:hi] = cid
        if 'A0' in by_id and 'A4' in by_id:
            lo, hi = int(by_id['A0']['frame_index']), int(by_id['A4']['frame_index'])
            cycle_progress[lo:hi+1] = np.arange(hi-lo+1)/max(1,hi-lo)
        for skill, ids in ANCHOR_IDS.items():
            offset, which, cycles = nearest[skill]
            for a in anchors:
                if a['id'] not in ids: continue
                delta = timestamps[selected]-a['timestamp_s']
                better = np.abs(delta)<np.abs(offset)
                offset[better]=delta[better]; which[better]=a['id']; cycles[better]=cid
    phase[counts>1] = -2; cycle[counts>1] = -2; cycle_progress[counts>1]=np.nan
    return phase[selected], cycle[selected], cycle_progress[selected], nearest, True


def build_buffer(args):
    info = json.loads((args.normal_dataset/'meta/info.json').read_text())
    features = info['features']
    if features['action']['shape'] != [16] or features['observation.state']['shape'] != [16]: raise ValueError('Expected Kuavo 16D')
    if info['fps'] != 10: raise ValueError('Current recovery predictions are 10 Hz; explicit resampling required otherwise')
    fields = ['state','action','episode','frame','timestamp','progress','phase','cycle','cycle_progress']
    for skill in ANCHOR_IDS: fields += [skill+'_anchor_offset_s', skill+'_anchor_id', skill+'_anchor_cycle']
    chunks = {k: [] for k in fields}; inventory=[]; anchor_hashes={}
    for ep,state,action,ts,frame in episode_rows(args.normal_dataset):
        if args.normal_episodes is not None and ep not in args.normal_episodes: continue
        if not np.isfinite(state).all() or not np.isfinite(action).all(): raise ValueError('Nonfinite Normal demonstration')
        selected=full_chunk_indices(len(frame),50,args.buffer_stride)
        if not len(selected): continue
        path=args.anchors/f'episode_{ep:03d}_anchors.json'
        phase,cycle,progress,nearest,aligned=annotate_anchors(path,state,ts,selected)
        if aligned: anchor_hashes[str(ep)]=digest(path)
        vals=dict(state=state[selected], action=action[selected[:,None]+np.arange(50)],
                  episode=np.full(len(selected),ep),frame=selected,timestamp=ts[selected],
                  progress=selected/max(1,len(frame)-1),phase=phase,cycle=cycle,cycle_progress=progress)
        for skill,(offset,which,cids) in nearest.items():
            vals.update({skill+'_anchor_offset_s':offset,skill+'_anchor_id':which,skill+'_anchor_cycle':cids})
        for k in chunks: chunks[k].append(vals[k])
        inventory.append(dict(episode=ep,frames=len(frame),entries=len(selected),anchors_aligned=aligned))
    if not inventory: raise ValueError('No Normal buffer episodes')
    arrays={k:np.concatenate(v) for k,v in chunks.items()}
    arrays['arm_state']=arrays['state'][:,ARMS]; arrays['gripper_state']=arrays['state'][:,GRIP]
    np.savez_compressed(args.output/'normal_buffer.npz',**arrays)
    write_csv(args.output/'normal_buffer_inventory.csv',inventory)
    save_json(args.output/'buffer_manifest.json',dict(dataset=str(args.normal_dataset),info_sha256=digest(args.normal_dataset/'meta/info.json'),
        fps=info['fps'],features=features,episodes=len(inventory),entries=len(arrays['state']),stride_frames=args.buffer_stride,
        action_source='real Normal demonstration absolute target actions, NOT model predictions; only full 50-step unpadded chunks',
        state_source='actual observation.state, never substituted by action targets',timestamp='episode-relative seconds; not a shared wall clock',
        temporal_progress='frame/(episode_length-1)',cycle_progress='weak anchor A0..A4 time fraction, not task success',
        phase='weak auto candidate from per-cycle segments; -1 unknown, -2 overlapping; never treated as ground truth',
        anchors=str(args.anchors),anchor_sha256=anchor_hashes,anchor_ids=ANCHOR_IDS,alignment='anchor state/time checked against actual Normal data',
        pairing='No paired trajectories supplied; exploratory cross-trajectory retrieval; equal episode IDs do not imply pairing'))
    print('Buffer:',len(inventory),'episodes,',len(arrays['state']),'entries',flush=True)


def distance_components(states, actions, query_state, query_action):
    """All physical distances separate rad from gripper units, no model norm stats."""
    if states.shape[1:] != (16,) or actions.shape[1:] != (50,16) or query_action.shape != (50,16): raise ValueError('Invalid shapes')
    if not all(np.isfinite(x).all() for x in (states,actions,query_state,query_action)): raise ValueError('Nonfinite matching input')
    ds=states-query_state
    state_arm=np.sqrt(np.mean(ds[:,ARMS]**2,axis=1)); state_grip=np.sqrt(np.mean(ds[:,GRIP]**2,axis=1))
    delta=actions-query_action[None]
    arm_steps=np.mean(delta[:,:,ARMS]**2,axis=-1); grip_steps=np.mean(delta[:,:,GRIP]**2,axis=-1)
    return state_arm,state_grip,np.cumsum(arm_steps,axis=1),np.cumsum(grip_steps,axis=1)


def scores_and_gate(sa,sg,aa,ag,arm_scale,grip_scale):
    state=np.sqrt(((sa/arm_scale)**2+(sg/grip_scale)**2)/2)
    action=np.sqrt(((aa/arm_scale)**2+(ag/grip_scale)**2)/2)
    joint=np.sqrt((state**2+action**2)/2)
    gate=(sa<=arm_scale)&(sg<=grip_scale)&(aa<=arm_scale)&(ag<=grip_scale)
    return state,action,joint,gate


def ranked_indices(score, mask, k):
    valid=np.flatnonzero(mask & np.isfinite(score))
    if not len(valid): return np.array([],dtype=int)
    # Stable tie-break by buffer row index, reproducible on flat/static candidates.
    return valid[np.lexsort((valid,score[valid]))[:k]]


def recovery_table(config, skill):
    return {ep:(state,action,ts) for ep,state,action,ts,frame in episode_rows(Path(config[skill]['dataset']))}


def match_buffer(args, config):
    with np.load(args.output/'normal_buffer.npz',allow_pickle=False) as archive:
        buffer={key:archive[key] for key in archive.files}
    states,actions=buffer['state'],buffer['action']
    all_rows=[]; count_rows=[]; queries=[]
    for skill in args.skills:
        source=args.agreement/f'{skill}_recovery.npz'
        with np.load(source,allow_pickle=False) as archive:
            data={key:archive[key] for key in archive.files}
        manifest=json.loads((args.agreement/f'{skill}_recovery_manifest.json').read_text())
        real=recovery_table(config,skill)
        chosen=np.flatnonzero(data['progress']>=.8)
        for qi in chosen:
            ep,frame=int(data['episode'][qi]),int(data['frame'][qi])
            if args.episodes is not None and ep not in args.episodes: continue
            actual,gt,ts=real[ep]
            if not np.allclose(data['state'][qi],actual[frame],atol=1e-6,rtol=0): raise ValueError('Recovery cache state misaligned')
            if not np.allclose(data['gt'][qi,:int(data['valid'][qi])],gt[frame:frame+int(data['valid'][qi])],atol=1e-6,rtol=0): raise ValueError('Recovery GT cache misaligned')
            query=dict(skill=skill,query_index=int(qi),recovery_episode=ep,recovery_frame=frame,recovery_progress=float(data['progress'][qi]),
                       recovery_timestamp_s=float(ts[frame]),seed=int(data['seed'][qi]),pairing='cross_trajectory_exploratory')
            query['query_arm_motion_rms_25']=float(np.sqrt(np.mean((data['prediction'][qi,:25][:,ARMS]-data['state'][qi,ARMS])**2)))
            queries.append(query)
            sa,sg,aa_cumsum,ag_cumsum=distance_components(states,actions,data['state'][qi],data['prediction'][qi])
            for horizon in args.horizons:
                aa=np.sqrt(aa_cumsum[:,horizon-1]/horizon); ag=np.sqrt(ag_cumsum[:,horizon-1]/horizon)
                sd,ad,joint,gate=scores_and_gate(sa,sg,aa,ag,args.arm_scale,args.gripper_scale)
                for scope,mask in [('failure_progress',np.abs(buffer[skill+'_anchor_offset_s'])<=args.progress_window),('global_control',np.ones(len(states),bool))]:
                    base=dict(query,scope=scope,horizon=horizon,candidate_count=int(mask.sum()))
                    count=dict(base,**{f'pass_scale_{scale:g}':int(np.sum(mask&(sa<=args.arm_scale*scale)&(sg<=args.gripper_scale*scale)&(aa<=args.arm_scale*scale)&(ag<=args.gripper_scale*scale))) for scale in [.5,1.,2.]})
                    count_rows.append(count)
                    for method,score,eligible in [('state',sd,mask),('action',ad,mask),('joint',joint,mask),('joint_gated',joint,mask&gate)]:
                        indices=ranked_indices(score,eligible,args.top_k)
                        if not len(indices):
                            all_rows.append(dict(base,method=method,rank=0,matched=False,buffer_index=-1,normal_episode=-1,normal_frame=-1,normal_timestamp_s=np.nan,normal_progress=np.nan,
                                normal_phase='',normal_cycle=-1,anchor_id='',anchor_offset_s=np.nan,state_arm_rmse=np.nan,state_gripper_rmse=np.nan,action_arm_rmse=np.nan,action_gripper_rmse=np.nan,
                                state_score=np.nan,action_score=np.nan,joint_score=np.nan,passes_gate=False)); continue
                        for rank,j in enumerate(indices,1):
                            phase=int(buffer['phase'][j])
                            all_rows.append(dict(base,method=method,rank=rank,matched=True,buffer_index=int(j),normal_episode=int(buffer['episode'][j]),normal_frame=int(buffer['frame'][j]),
                                normal_timestamp_s=float(buffer['timestamp'][j]),normal_progress=float(buffer['progress'][j]),normal_phase=PHASES[phase] if phase>=0 else 'overlap' if phase==-2 else 'unknown',
                                normal_cycle=int(buffer[skill+'_anchor_cycle'][j]),anchor_id=str(buffer[skill+'_anchor_id'][j]),anchor_offset_s=float(buffer[skill+'_anchor_offset_s'][j]),
                                state_arm_rmse=float(sa[j]),state_gripper_rmse=float(sg[j]),action_arm_rmse=float(aa[j]),action_gripper_rmse=float(ag[j]),
                                state_score=float(sd[j]),action_score=float(ad[j]),joint_score=float(joint[j]),passes_gate=bool(gate[j])))
            print(f'A {skill} ep={ep} frame={frame}: {len(queries)} queries',flush=True)
        save_json(args.output/f'{skill}_A_source.json',dict(source=str(source),source_sha256=digest(source),manifest=manifest))
    if not queries: raise ValueError('No last20% recovery queries')
    enrich_matching_rows(all_rows,args,states,actions)
    write_csv(args.output/'A_queries.csv',queries); write_csv(args.output/'A_matches.csv',all_rows); write_csv(args.output/'A_gate_counts.csv',count_rows)
    save_json(args.output/'A_manifest.json',dict(progress_neighborhood='per-cycle anchors; NOT matching global temporal percentages',anchor_ids=ANCHOR_IDS,window_seconds=args.progress_window,
        arm_scale_rad=args.arm_scale,gripper_scale=args.gripper_scale,joint_score='sqrt((state_arm/arm_scale)^2+(state_gripper/gripper_scale)^2+(action_arm/arm_scale)^2+(action_gripper/gripper_scale)^2)/2',
        gate='ALL four physical distances <= corresponding scales; not a robot safety threshold',horizons=args.horizons,top_k=args.top_k,
        primary_scope='failure_progress',control_scope='global_control',buffer_stride=args.buffer_stride,
        pairing='cross-trajectory exploratory; user confirmed no paired recordings',query_action='Recovery VLA full physical prediction from existing agreement NPZ'))


def enrich_matching_rows(rows,args,states,actions):
    cached={}
    for skill in args.skills:
        with np.load(args.agreement/f'{skill}_recovery.npz',allow_pickle=False) as archive:
            cached[skill]={key:archive[key] for key in ['prediction','state']}
    for row in rows:
        row['motion_delta_rmse_rad']=np.nan; row['candidate_arm_motion_rms']=np.nan; row['query_arm_motion_rms']=np.nan; row['motion_direction_cos']=np.nan
        if not row['matched']: continue
        source=cached[row['skill']];qi=row['query_index'];j=row['buffer_index'];h=row['horizon']
        qdelta=source['prediction'][qi,:h][:,ARMS]-source['state'][qi,ARMS]
        cdelta=actions[j,:h][:,ARMS]-states[j,ARMS]
        row['motion_delta_rmse_rad']=float(np.sqrt(np.mean((qdelta-cdelta)**2)))
        row['candidate_arm_motion_rms']=float(np.sqrt(np.mean(cdelta**2)))
        row['query_arm_motion_rms']=float(np.sqrt(np.mean(qdelta**2)))
        row['motion_direction_cos']=cosine(qdelta.mean(axis=0),cdelta.mean(axis=0))


def end_frame_indices(length,last_frames):
    return np.arange(max(0,length-last_frames),length,dtype=int)


class PrefixObserver:
    """Synchronous read-only diagnostic on the existing inference prefix hook."""
    def __init__(self, path):
        from progress_monitor.online_monitor import VisionProbe
        self.probe=VisionProbe(path); self.result=None

    def __call__(self, hidden,pad,image_masks,language_masks):
        import torch
        from progress_monitor.extract_lingbot_features import pool_prefix
        vision_tokens=hidden.shape[1]-language_masks.shape[-1]
        if vision_tokens<=0 or vision_tokens%image_masks.numel(): raise ValueError('Unknown prefix layout')
        mask=pad.detach().bool().clone()
        mask[:,:vision_tokens]&=image_masks.reshape(1,-1).bool().repeat_interleave(vision_tokens//image_masks.numel(),dim=1).to(mask.device)
        pooled=pool_prefix(hidden.detach(),mask,vision_tokens,'vision').to(dtype=torch.float16,device='cpu').float()
        self.result=self.probe.probabilities(pooled)


def image_sheet(observations,labels,target):
    from PIL import Image,ImageDraw
    cameras=sorted(k for k in observations[0] if k.startswith('observation.images.'))
    w,h=280,180
    canvas=Image.new('RGB',(w*len(cameras),h*len(observations)),(245,245,245)); draw=ImageDraw.Draw(canvas)
    for row,(obs,label) in enumerate(zip(observations,labels)):
        for col,key in enumerate(cameras):
            im=Image.fromarray(obs[key]); im.thumbnail((w,h-38))
            canvas.paste(im,(col*w,row*h+38));draw.text((col*w+3,row*h+2),key.split('.')[-1],fill='black');draw.text((col*w+3,row*h+18),label,fill='black')
    target.parent.mkdir(parents=True,exist_ok=True); canvas.save(target,quality=88)


def predict_end(args, config):
    import torch
    started=time.monotonic()
    policy=load_offline_policy(config['normal'],args.denoising_steps)
    from deploy.lingbot_vla_policy import set_seed_everywhere
    observer=PrefixObserver(args.probe) if args.probe else None
    if observer:
        if Path(observer.probe.provenance['checkpoint']).resolve()!=Path(config['normal']['checkpoint']).resolve(): raise ValueError('Probe and Normal checkpoint mismatch')
        if observer.probe.provenance['camera_order']!=policy.vla.feature_transform.feature_config.images: raise ValueError('Probe camera order mismatch')
        policy.vla.model._progress_prefix_observer=observer
    for skill in args.skills:
        dataset,meta,records=open_offline_dataset(config[skill]['dataset'],50)
        arrays={k:[] for k in ['prediction','gt','state','episode','frame','timestamp','progress','valid','seed','input_sha256','phase_probabilities']}
        for record in records:
            ep=int(record['episode_index'])
            if args.episodes is not None and ep not in args.episodes: continue
            start,end=int(record['dataset_from_index']),int(record['dataset_to_index'])
            observations=[]; labels=[]
            for frame in end_frame_indices(end-start,args.last_frames):
                sample=dataset[start+int(frame)]
                obs,sha=offline_observation(sample,policy.vla.feature_transform.org_features,config['normal']['prompt'])
                observations.append(copy.deepcopy(obs))
                seed=args.seed+ep*100000+int(frame)
                set_seed_everywhere(seed)
                if observer: observer.result=None
                pred=policy.infer(copy.deepcopy(obs))['action']
                if pred.shape!=(50,16) or not np.isfinite(pred).all(): raise ValueError('Invalid end-state prediction')
                if observer and observer.result is None: raise RuntimeError('Progress observer did not produce a diagnostic')
                probabilities=observer.result if observer else [np.nan]*6
                timestamp=float(sample['timestamp'])
                values=[pred,sample['action'].cpu().numpy().copy(),obs['observation.state'].copy(),ep,frame,timestamp,frame/max(1,end-start-1),min(50,end-start-frame),seed,sha,probabilities]
                for k,v in zip(arrays,values): arrays[k].append(v)
                phase=PHASES[int(np.argmax(probabilities))] if observer else 'none'
                labels.append(f'ep={ep} f={frame} t={timestamp:.1f}s phase={phase}')
            image_sheet(observations,labels,args.output/'keyframes'/skill/f'episode_{ep:03d}.jpg')
            print(f'B {skill} ep={ep}, samples={len(arrays["frame"])}',flush=True)
        if not arrays['frame']: raise ValueError('No end frames')
        np.savez_compressed(args.output/f'{skill}_end_normal.npz',**{k:np.asarray(v) for k,v in arrays.items()})
        save_json(args.output/f'{skill}_B_manifest.json',dict(policy=config['normal'],dataset=config[skill]['dataset'],last_frames=args.last_frames,
            denoising_steps=args.denoising_steps,seed=args.seed,phase_classes=PHASES,probe=str(args.probe) if observer else None,
            probe_sha256=observer.probe.sha256 if observer else None,probe_provenance=observer.probe.provenance if observer else None,
            monitor_limitations=['Normal-trained probe on Recovery scenes; domain shift','PIL resize differs from probe training torchvision Resize','Process classification is not success or recovery-completion evidence'],
            action_space='physical absolute 16D; per-model FeatureTransform.unapply applied once',gt='only recorded Recovery suffix; no true Normal continuation beyond recording',
            inference_input='actual current 3 camera images + actual current state + Normal prompt; no future GT input',elapsed_seconds=time.monotonic()-started))
        del dataset
    policy.vla.model._progress_prefix_observer=None


def cosine(a,b,eps=.01):
    if min(np.sqrt(np.mean(a*a)),np.sqrt(np.mean(b*b)))<=eps: return float('nan')
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))


def plot_chunk(normal, recovery, reference, state, gt, valid, title,path, primary_label="Normal prediction"):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(8,2,figsize=(14,21),sharex=True)
    for dim,ax in enumerate(axes.flat):
        ax.plot(normal[:,dim],label=primary_label)
        if recovery is not None: ax.plot(recovery[:,dim],label='Recovery prediction',alpha=.8)
        if reference is not None: ax.plot(reference[:,dim],label='Normal demo candidate',alpha=.8)
        ax.plot(np.arange(valid),gt[:valid,dim],label='recorded Recovery GT',color='black')
        ax.axhline(state[dim],color='gray',ls=':',label='actual state')
        ax.axvline(4,color='gray',alpha=.2);ax.axvline(24,color='gray',alpha=.2)
        ax.set_ylabel(f'dim {dim}'+(' grip' if dim in [7,15] else ' rad')); ax.grid(alpha=.2)
        if dim==0: ax.legend(fontsize=7)
    fig.suptitle(title);fig.tight_layout();fig.savefig(path,dpi=110);plt.close(fig)


def read_rgb_observation(root, ep, frame):
    """Read only three RGB cameras with the native LeRobot timestamp decoder."""
    import pyarrow.parquet as pq
    import torch
    from lerobot.datasets.video_utils import decode_video_frames
    root=Path(root);info=json.loads((root/'meta/info.json').read_text())
    metadata=pq.read_table(root/'meta/episodes',filters=[('episode_index','=',int(ep))]).to_pylist()
    if len(metadata)!=1: raise ValueError('Missing/duplicate episode metadata')
    meta=metadata[0]
    data_path=root/info['data_path'].format(chunk_index=meta['data/chunk_index'],file_index=meta['data/file_index'])
    records=pq.read_table(data_path,columns=['frame_index','timestamp','observation.state'],filters=[('episode_index','=',int(ep)),('frame_index','=',int(frame))]).to_pylist()
    if len(records)!=1: raise ValueError('Missing/duplicate frame')
    sample=records[0];obs={'observation.state':np.asarray(sample['observation.state'],dtype=np.float32)}
    for key in sorted(k for k in info['features'] if k.startswith('observation.images.')):
        prefix='videos/'+key
        path=root/info['video_path'].format(video_key=key,chunk_index=meta[prefix+'/chunk_index'],file_index=meta[prefix+'/file_index'])
        timestamp=float(sample['timestamp'])+meta[prefix+'/from_timestamp']
        decoded=decode_video_frames(path,[timestamp],tolerance_s=1/info['fps']-1e-4,backend='torchcodec')[0]
        obs[key]=(decoded*255).to(torch.uint8).permute(1,2,0).cpu().numpy()
    return obs,float(sample['timestamp'])


def historical_previews(args,config,matches,buffer):
    target=args.output/'A_examples';target.mkdir(exist_ok=True)
    for skill in args.skills:
        selected=matches[(matches.skill==skill)&(matches.scope=='failure_progress')&(matches.method=='joint')&(matches.horizon==25)&(matches['rank']==1)]
        eps=np.sort(selected.recovery_episode.unique())
        eps=eps[np.unique(np.rint(np.linspace(0,len(eps)-1,min(args.plot_episodes,len(eps)))).astype(int))] if len(eps) else []
        with np.load(args.agreement/f'{skill}_recovery.npz') as archive: rec={k:archive[k] for k in archive.files}
        for ep in eps:
            row=selected[selected.recovery_episode==ep].sort_values('recovery_frame').iloc[-1]
            qi=int(row.query_index);j=int(row.buffer_index);nep=int(row.normal_episode);nf=int(row.normal_frame)
            observations=[];labels=[]
            obs,ts=read_rgb_observation(config[skill]['dataset'],int(ep),int(row.recovery_frame))
            observations.append(obs);labels.append(f'Recovery ep={ep} f={int(row.recovery_frame)} t={ts:.1f}s')
            for offset in [0,10,25,49]:
                obs,ts=read_rgb_observation(args.normal_dataset,nep,nf+offset)
                if offset==0 and not np.allclose(obs['observation.state'],buffer['state'][j],atol=1e-6): raise ValueError('Candidate preview state mismatch')
                observations.append(obs);labels.append(f'Normal ep={nep} f={nf+offset} t={ts:.1f}s')
            image_sheet(observations,labels,target/f'{skill}_recovery_ep{int(ep):03d}_images.jpg')
            plot_chunk(rec['prediction'][qi],None,buffer['action'][j],rec['state'][qi],rec['gt'][qi],int(rec['valid'][qi]),
                f'{skill}: Recovery ep={ep} vs progress-local Normal ep={nep} f={nf} | exploratory',target/f'{skill}_recovery_ep{int(ep):03d}_actions.png',primary_label='Recovery prediction')


def analyze(args,config):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    saved=json.loads((args.output/'A_manifest.json').read_text())
    args.arm_scale=saved['arm_scale_rad'];args.gripper_scale=saved['gripper_scale'];args.progress_window=saved['window_seconds'];args.horizons=saved['horizons']
    args.buffer_stride=json.loads((args.output/'buffer_manifest.json').read_text())['stride_frames']
    matches=pd.read_csv(args.output/'A_matches.csv'); counts=pd.read_csv(args.output/'A_gate_counts.csv')
    with np.load(args.output/'normal_buffer.npz',allow_pickle=False) as archive:
        buffer={key:archive[key] for key in archive.files}
    if 'motion_delta_rmse_rad' not in matches.columns:
        enriched=matches.to_dict('records')
        enrich_matching_rows(enriched,args,buffer['state'],buffer['action'])
        write_csv(args.output/'A_matches.csv',enriched)
        matches=pd.DataFrame(enriched)
    summary_a=[]; summary_b=[]; b_rows=[]
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for col,skill in enumerate(args.skills):
        best=matches[(matches.skill==skill)&(matches['rank']==1)&(matches.scope=='failure_progress')]
        for horizon in args.horizons:
            for method in ['state','action','joint','joint_gated']:
                sub=best[(best.horizon==horizon)&(best.method==method)]
                summary_a.append(dict(skill=skill,horizon=horizon,method=method,queries=int(len(counts[(counts.skill==skill)&(counts.horizon==horizon)&(counts.scope=='failure_progress')])),
                    matched_queries=len(sub),state_arm_rmse=float(sub.state_arm_rmse.mean()),action_arm_rmse=float(sub.action_arm_rmse.mean()),
                    state_gripper_rmse=float(sub.state_gripper_rmse.mean()),action_gripper_rmse=float(sub.action_gripper_rmse.mean()),pass_fraction=float(sub.passes_gate.mean()) if len(sub) else np.nan))
        for method,color in [('state','tab:blue'),('action','tab:orange'),('joint','tab:green')]:
            sub=best[(best.horizon==25)&(best.method==method)]
            axes[0,col].scatter(sub.state_arm_rmse,sub.action_arm_rmse,s=10,alpha=.45,label=method,color=color)
        axes[0,col].axvline(args.arm_scale,color='gray',ls=':');axes[0,col].axhline(args.arm_scale,color='gray',ls=':')
        axes[0,col].set(title=f'{skill} progress-local, H=25',xlabel='state arm RMSE (rad)',ylabel='action arm RMSE (rad)');axes[0,col].legend()
        for scope in ['failure_progress','global_control']:
            cc=counts[(counts.skill==skill)&(counts.scope==scope)]
            axes[1,col].plot(args.horizons,[float((cc[cc.horizon==h]['pass_scale_1']>0).mean()) for h in args.horizons],marker='o',label=scope)
        axes[1,col].set(title='Any candidate passing all four gates',xlabel='action horizon',ylabel='query fraction',ylim=(-.02,1.02));axes[1,col].legend()
        target=args.output/f'{skill}_end_normal.npz'
        if not target.exists(): continue
        with np.load(target,allow_pickle=False) as archive:
            data={key:archive[key] for key in archive.files}
        with np.load(args.agreement/f'{skill}_recovery.npz',allow_pickle=False) as archive:
            rec={key:archive[key] for key in archive.files}
        # Reference selection uses Recovery action, not the Normal prediction being assessed.
        references={}
        for ep in np.unique(data['episode']):
            ending=best[(best.horizon==25)&(best.method=='joint')&(best.recovery_episode==ep)].sort_values('recovery_frame')
            if len(ending): references[int(ep)]=int(ending.iloc[-1].buffer_index)
        for i in range(len(data['frame'])):
            ep=int(data['episode'][i]); frame=int(data['frame'][i]); state=data['state'][i]; pred=data['prediction'][i]
            valid=int(data['valid'][i]); j=references.get(ep)
            endpoint_rec=np.flatnonzero(rec['episode']==ep)
            endpoint_rec=endpoint_rec[np.argmax(rec['frame'][endpoint_rec])] if len(endpoint_rec) else None
            for horizon in args.horizons:
                row=dict(skill=skill,episode=ep,frame=frame,timestamp=float(data['timestamp'][i]),horizon=horizon,valid_recovery_gt=min(valid,horizon),reference_buffer_index=j if j is not None else -1,
                    phase=PHASES[int(np.argmax(data['phase_probabilities'][i]))] if np.isfinite(data['phase_probabilities'][i]).all() else 'unavailable',
                    phase_confidence=float(np.nanmax(data['phase_probabilities'][i])) if np.isfinite(data['phase_probabilities'][i]).any() else np.nan)
                for group,ids in [('left',GROUPS['left']),('right',GROUPS['right']),('arms',ARMS),('grippers',GRIP)]:
                    dx=pred[:horizon,ids]-state[ids]
                    row[group+'_displacement_rms']=float(np.sqrt(np.mean(dx**2)))
                    row[group+'_first_jump_max']=float(np.max(np.abs(pred[0,ids]-state[ids])))
                    row[group+'_path_step_rms']=float(np.sqrt(np.mean(np.diff(np.vstack([state[ids],pred[:horizon,ids]]),axis=0)**2)))
                    row[group+'_recovery_gt_mae']=float(np.mean(np.abs(pred[:min(valid,horizon),ids]-data['gt'][i,:min(valid,horizon)][:,ids])))
                    if j is not None:
                        ref=buffer['action'][j,:horizon][:,ids]; rs=buffer['state'][j,ids]
                        row[group+'_normal_demo_mae']=float(np.mean(np.abs(pred[:horizon,ids]-ref)))
                        row[group+'_hold_demo_mae']=float(np.mean(np.abs(state[ids]-ref)))
                        row[group+'_recovery_end_demo_mae']=float(np.mean(np.abs(rec['prediction'][endpoint_rec,:horizon][:,ids]-ref))) if endpoint_rec is not None else np.nan
                        row[group+'_normal_demo_direction_cos']=cosine(dx.mean(axis=0),(ref-rs).mean(axis=0))
                    else:
                        for suffix in ['normal_demo_mae','hold_demo_mae','recovery_end_demo_mae','normal_demo_direction_cos']: row[group+'_'+suffix]=np.nan
                for hand,index in [('left',7),('right',15)]:
                    row[hand+'_gripper_start']=float(pred[0,index]);row[hand+'_gripper_end']=float(pred[horizon-1,index])
                    row[hand+'_gripper_switches']=int(np.sum(np.diff(pred[:horizon,index]>=.5)!=0))
                b_rows.append(row)
        df=pd.DataFrame([r for r in b_rows if r['skill']==skill])
        for horizon in args.horizons:
            sub=df[df.horizon==horizon]
            columns=['arms_displacement_rms','left_displacement_rms','right_displacement_rms','arms_first_jump_max','arms_normal_demo_mae','arms_normal_demo_direction_cos','arms_recovery_gt_mae','arms_hold_demo_mae','arms_recovery_end_demo_mae']
            means=sub.groupby('episode')[columns].mean().mean()
            summary_b.append(dict(skill=skill,horizon=horizon,episodes=int(sub.episode.nunique()),observations=len(sub),**means.to_dict()))
        phase_rows=[]
        for i in range(len(data['frame'])):
            probs=data['phase_probabilities'][i]
            phase_rows.append(dict(episode=int(data['episode'][i]),frame=int(data['frame'][i]),timestamp=float(data['timestamp'][i]),**{name:float(p) for name,p in zip(PHASES,probs)}))
        write_csv(args.output/f'{skill}_B_phase_probabilities.csv',phase_rows)
        # Inspect all episode endpoints, plus representative start of last-frame window.
        chunks_dir=args.output/'chunks'/skill;chunks_dir.mkdir(parents=True,exist_ok=True)
        plot_eps=np.unique(data['episode'])
        plot_eps=plot_eps[np.unique(np.rint(np.linspace(0,len(plot_eps)-1,min(args.plot_episodes,len(plot_eps)))).astype(int))]
        for ep in plot_eps:
            ids=np.flatnonzero(data['episode']==ep);i=ids[-1];j=references.get(int(ep))
            ri=np.flatnonzero((rec['episode']==ep)&(rec['frame']==data['frame'][i]))
            plot_chunk(data['prediction'][i],rec['prediction'][ri[0]] if len(ri) else None,buffer['action'][j] if j is not None else None,
                data['state'][i],data['gt'][i],int(data['valid'][i]),f'{skill} ep={ep}, actual end observation | Normal demo reference is exploratory',chunks_dir/f'episode_{int(ep):03d}.png')
    for ax in axes.flat: ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(args.output/'A_overview.png',dpi=150);plt.close(fig)
    write_csv(args.output/'A_summary.csv',summary_a)
    if b_rows:
        write_csv(args.output/'B_metrics.csv',b_rows);write_csv(args.output/'B_summary.csv',summary_b)
        fig,axes=plt.subplots(1,len(args.skills),figsize=(5*len(args.skills),4),squeeze=False)
        for ax,skill in zip(axes.flat,args.skills):
            sub=pd.DataFrame([r for r in summary_b if r['skill']==skill])
            for side in ['left','right']: ax.plot(sub.horizon,sub[side+'_displacement_rms'],marker='o',label=side)
            ax.set(title=skill+' Normal end-state prediction',xlabel='Predicted steps',ylabel='Target displacement RMS (rad)');ax.grid(alpha=.2);ax.legend()
        fig.tight_layout();fig.savefig(args.output/'B_overview.png',dpi=150);plt.close(fig)
    historical_previews(args,config,matches,buffer)
    report(args,summary_a,summary_b,counts,b_rows)


def report(args,a,b,counts,b_rows):
    lines=['# 离线历史匹配与 Recovery 末状态 Normal 预测','',
           '全部离线；无机器人指令、无模型训练、无切换或 blending。',
           '**没有配对数据，全部匹配仅为跨轨迹探索性检索，不代表真实接续轨迹。**',
           f'Normal buffer: {json.loads((args.output/"buffer_manifest.json").read_text())["entries"]} entries; stride={args.buffer_stride} frames; full 50-step real demonstration actions.',
           '时间戳为各录像相对时间，不能对齐不同录像；progress同时保存全局时间比例、循环时间比例及弱阶段标签。',
           '', '## A：先限定 failure 附近的任务进度',
           f'主实验：multi/front 在每循环 A2 附近 ±{args.progress_window:g}s；right 在 A2a/A2b/A3 附近 ±{args.progress_window:g}s。',
           '窗口是基于任务语义的假设；锚点虽已验证状态/时间对齐，但属于自动候选而非失败事件真值。Normal 示范本身没有 failure 发生标注。',
           'global_control 只作全库检索对照，不能代替主实验的进度约束。',
           f'状态与动作分别计算双臂RMSE(rad)和夹爪RMSE(0..1)，再按 {args.arm_scale:g}rad / {args.gripper_scale:g} 归一化；joint为四项标准化距离RMS。',
           '候选通过要求四项分别达标，不以加权总分掩盖其中一项。阈值为离线探索参数，不是切换或安全阈值。',
           '', '| Skill | Horizon | State-nearest: state/action rad | Action-nearest: state/action rad | Joint: state/action rad | 有达标候选的query比例 |', '|---|---:|---|---|---|---:|']
    for skill in args.skills:
        for h in args.horizons:
            rows={r['method']:r for r in a if r['skill']==skill and r['horizon']==h}
            values=[f"{rows[m]['state_arm_rmse']:.3f}/{rows[m]['action_arm_rmse']:.3f}" for m in ['state','action','joint']]
            c=counts[(counts.skill==skill)&(counts.scope=='failure_progress')&(counts.horizon==h)]
            lines.append(f'| {skill} | {h} | '+ ' | '.join(values)+f' | {(c["pass_scale_1"]>0).mean():.1%} |')
    lines+=['','## B：实际最后几帧输入 Normal',f'每条Recovery最后{args.last_frames}个连续真实观测，Normal prompt + Normal norm stats，保存完整50步；重点比较5/10/25步。',
            '读取同帧三路相机与实际状态；零action仅用于原生预处理占位，未来GT不作为模型输入。',
            'Progress Monitor 使用现有只读prefix observer，不更改VLA输出。Monitor在Normal数据训练，Recovery图像属于分布变化，PIL resize也与其训练预处理不同，阶段概率仅供辅助诊断。',
            'Normal-demo reference 来自 A 的末帧进度约束联合近邻（使用 Recovery prediction 检索，未用待测 Normal prediction 选择）；未匹配时保留缺失，不随意替换。',
            '记录尾部仅剩1–5帧Recovery GT，不能将其当作后续50步Normal任务接续真值。',
            '', '| Skill | Horizon | 左臂目标位移RMS rad | 右臂目标位移RMS rad | Normal示范参考MAE rad | 参考方向cos |', '|---|---:|---:|---:|---:|---:|']
    for r in b: lines.append(f"| {r['skill']} | {r['horizon']} | {r['left_displacement_rms']:.3f} | {r['right_displacement_rms']:.3f} | {r['arms_normal_demo_mae']:.3f} | {r['arms_normal_demo_direction_cos']:.3f} |")
    if b_rows:
        import pandas as pd
        df=pd.DataFrame(b_rows); endpoints=df[df.horizon==25].sort_values('frame').groupby(['skill','episode'],as_index=False).tail(1)
        write_csv(args.output/'B_endpoint_summary.csv',endpoints.to_dict('records'))
        lines+=['','### 末帧过程分类（仅对当前图像的辅助诊断，不是动作执行结果）']
        for skill in args.skills:
            sub=endpoints[endpoints.skill==skill]
            lines.append(f'- {skill}: '+', '.join(f'{name}={int(number)}' for name,number in sub.phase.value_counts().items())+f'; mean max probability={sub.phase_confidence.mean():.3f}')
        lines+=['','### 同一Normal示范参考上的动作误差对照（末帧，MAE rad）',
                '| Skill | Normal前25步 | 静止hold前25步 | Recovery末帧预测前25步 |', '|---|---:|---:|---:|']
        for skill in args.skills:
            sub=endpoints[endpoints.skill==skill]
            lines.append(f'| {skill} | {sub.arms_normal_demo_mae.mean():.3f} | {sub.arms_hold_demo_mae.mean():.3f} | {sub.arms_recovery_end_demo_mae.mean():.3f} |')
        lines+=['该参考来自未配对Normal近邻，误差较小只能说明动作形状/目标更相似，不能证明场景或任务接续正确。']
    lines+=['','## 产物与解释边界',
            '- `A_matches.csv`：三种排序、门限检索及top-k候选；`A_gate_counts.csv`：0.5/1/2倍阈值敏感性；`A_overview.png`：状态与动作检索折衷。',
            '- `normal_buffer.npz`：实际状态、夹爪状态、真实action chunk、进度、锚点偏移和相对时间戳。',
            '- `{skill}_end_normal.npz`：Normal完整预测、同帧状态、GT有效长度、timestamp、输入hash、phase probabilities。',
            '- `keyframes/{skill}/episode_NNN.jpg`：实际最后几帧三路相机contact sheet；`chunks/{skill}/episode_NNN.png`：代表轨迹的16维预测、Recovery、Normal示范与可用GT对比。',
            '- `A_examples/`：代表匹配的Recovery当前图像、Normal候选当前及后续图像、动作对比。',
            '- `B_metrics.csv`、`B_summary.csv`、`B_overview.png`：分窗口位移、首步偏移、参考动作差异、方向和夹爪变化。',
            '只有动作、姿态近邻和阶段诊断，不能证明包裹抓取/放置成功、场景一致、碰撞可行或真实接续成功。']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['buffer','match','predict-end','analyze','run'],default='run')
    p.add_argument('--normal-dataset',type=Path,default=NORMAL_DATA);p.add_argument('--anchors',type=Path,default=ANCHORS)
    p.add_argument('--agreement',type=Path,default=ROOT/'outputs/action_agreement_full')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/action_continuation')
    p.add_argument('--skills',nargs='+',choices=['multi','right','front'],default=['multi','right','front'])
    p.add_argument('--normal-episodes',nargs='+',type=int);p.add_argument('--episodes',nargs='+',type=int)
    p.add_argument('--buffer-stride',type=int,default=10);p.add_argument('--progress-window',type=float,default=2.)
    p.add_argument('--arm-scale',type=float,default=.1);p.add_argument('--gripper-scale',type=float,default=.2)
    p.add_argument('--horizons',nargs='+',type=int,default=[5,10,25,50]);p.add_argument('--top-k',type=int,default=5)
    p.add_argument('--plot-episodes',type=int,default=3)
    p.add_argument('--last-frames',type=int,default=5);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--denoising-steps',type=int,default=10);p.add_argument('--probe',type=Path,default=PROBE)
    p.add_argument('--no-probe',action='store_true',help='Disable optional diagnostic progress head')
    args=p.parse_args()
    if args.no_probe: args.probe=None
    for key in ['normal_dataset','anchors','agreement','output','probe']:
        value=getattr(args,key)
        if value is not None: setattr(args,key,value.resolve())
    args.output.mkdir(parents=True,exist_ok=True)
    if min(args.buffer_stride,args.progress_window,args.arm_scale,args.gripper_scale,args.top_k,args.last_frames,args.denoising_steps,args.plot_episodes)<=0: p.error('positive parameters required')
    if len(set(args.horizons))!=len(args.horizons) or not all(1<=h<=50 for h in args.horizons): p.error('horizons must be unique in [1,50]')
    args.horizons=sorted(args.horizons)
    config=configuration()
    if args.stage=='buffer': build_buffer(args)
    elif args.stage=='match': match_buffer(args,config)
    elif args.stage=='predict-end': predict_end(args,config)
    elif args.stage=='analyze': analyze(args,config)
    else:
        build_buffer(args);match_buffer(args,config);predict_end(args,config);analyze(args,config)

if __name__=='__main__': main()
