#!/usr/bin/env python3
"""Offline Lingbot Normal/Recovery comparison. No ROS, RPC or robot imports.

Stages: preflight, predict (one policy), analyze, run (isolated subprocesses).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

os.environ.setdefault('HF_DATASETS_CACHE', '/tmp/action_agreement_hf')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/action_agreement_mpl')

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'kuavo_model/external_models/lingbot-vla'
GROUPS = {'left': np.arange(7), 'right': np.arange(8, 15),
          'arms': np.r_[0:7, 8:15], 'grippers': np.array([7, 15])}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration():
    import yaml
    server = yaml.safe_load((ROOT / 'configs/server/lingbot_package_skills.yaml').read_text())
    demo = yaml.safe_load((ROOT / 'configs/deploy/lingbot_skill_demo.yaml').read_text())
    result = {}
    for skill in ('normal', 'multi', 'right', 'front'):
        args = server['adapters']['package_' + skill]['args']
        checkpoint = Path(args['checkpoint'])
        train = yaml.safe_load((checkpoint / 'lingbotvla_cli.yaml').read_text())
        result[skill] = dict(checkpoint=str(checkpoint), norm=args['robot_norm_path'],
                             dataset=train['data']['train_path'], robot=train['data']['data_name'],
                             horizon=int(train['train']['chunk_size']),
                             prompt=demo['normal_instruction'] if skill == 'normal' else demo['recovery_skills'][skill]['instruction'],
                             norm_sha256=digest(args['robot_norm_path']),
                             config_sha256=digest(checkpoint / 'lingbotvla_cli.yaml'))
    return result


def metrics(normal, recovery, gt, state, valid, short=5, motion_epsilon=0.01):
    """Physical units only; padded GT never participates. Cosine undefined at rest."""
    if normal.shape != recovery.shape or normal.ndim != 2 or normal.shape[1] != 16:
        raise ValueError('Predictions must share [H,16] Kuavo layout')
    if gt.shape != normal.shape or state.shape != (16,) or not 0 < valid <= len(gt):
        raise ValueError('Invalid GT/state/valid horizon')
    if not all(np.isfinite(x).all() for x in (normal, recovery, gt, state)):
        raise ValueError('Nonfinite action/state')
    out = {'gt_valid_steps': valid}
    for group, ids in GROUPS.items():
        for label, x, y in [('nr', normal, recovery), ('normal_gt', normal[:valid], gt[:valid]),
                             ('recovery_gt', recovery[:valid], gt[:valid])]:
            delta = x[:, ids] - y[:, ids]
            out[f'{group}_{label}_mae'] = float(np.abs(delta).mean())
            out[f'{group}_{label}_rmse'] = float(np.sqrt(np.square(delta).mean()))
            out[f'{group}_{label}_short_mae'] = float(np.abs(delta[:short]).mean())
        # Compare the same future support for all three, including at episode tails.
        k = min(short, valid, len(normal))
        vectors = {}
        for label, x in [('normal', normal), ('recovery', recovery), ('gt', gt)]:
            displacement = x[:k, ids] - state[ids]
            vectors[label] = displacement.mean(axis=0)
            out[f'{group}_{label}_motion_rms'] = float(np.sqrt(np.mean(displacement ** 2)))
            out[f'{group}_{label}_path_rms'] = float(np.sqrt(np.mean(np.diff(np.vstack([state[ids], x[:k, ids]]), axis=0) ** 2)))
        for label, a, b in [('nr', 'normal', 'recovery'), ('normal_gt', 'normal', 'gt'), ('recovery_gt', 'recovery', 'gt')]:
            va, vb = vectors[a], vectors[b]
            moving = min(np.sqrt(np.mean(va ** 2)), np.sqrt(np.mean(vb ** 2))) > motion_epsilon
            out[f'{group}_{label}_direction_cos'] = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb))) if moving else float('nan')
        out[f'{group}_both_stationary'] = int(max(out[f'{group}_normal_motion_rms'], out[f'{group}_recovery_motion_rms']) <= motion_epsilon)
    out['gripper_binary_agreement'] = float(np.mean((normal[:, [7, 15]] >= .5) == (recovery[:, [7, 15]] >= .5)))
    return out


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def preflight(args, config):
    import pandas as pd
    import torch
    report = {'cuda_available': torch.cuda.is_available(), 'torch': torch.__version__,
              'progress_definition': 'frame_index / (episode_length - 1), temporal proxy, not task success',
              'evaluation_split': 'existing training data; no held-out claim', 'policies': config, 'datasets': {}}
    for skill in args.skills:
        c = config[skill]; root = Path(c['dataset']); info = json.loads((root / 'meta/info.json').read_text())
        files = sorted(root.glob('data/**/*.parquet'))
        data = pd.concat([pd.read_parquet(p, columns=['episode_index', 'frame_index', 'action', 'observation.state']) for p in files], ignore_index=True)
        episodes = data.groupby('episode_index').size()
        report['datasets'][skill] = dict(root=str(root), episodes=len(episodes), frames=len(data), fps=info['fps'],
                                         min_frames=int(episodes.min()), max_frames=int(episodes.max()),
                                         features=info['features'], video_files=len(list(root.glob('videos/**/*.mp4'))))
        rows = []
        for episode, frame in data.groupby('episode_index'):
            frame = frame.sort_values('frame_index'); action = np.stack(frame.action); state = np.stack(frame['observation.state'])
            for i in np.unique(np.rint(np.linspace(0, len(frame)-1, args.points)).astype(int)):
                valid = min(c['horizon'], len(frame)-i)
                row = dict(episode=int(episode), frame=i, progress=i/max(1,len(frame)-1), gt_valid_steps=valid)
                for group, ids in GROUPS.items():
                    row[group+'_gt_motion_rms'] = float(np.sqrt(np.mean((action[i:i+min(args.short, valid), ids]-state[i, ids])**2)))
                rows.append(row)
        write_csv(args.output / f'{skill}_gt_inventory.csv', rows)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, group in zip(axes, ('arms', 'grippers')):
            for ep in sorted(set(row['episode'] for row in rows)):
                trajectory = [row for row in rows if row['episode'] == ep]
                ax.plot([row['progress'] for row in trajectory], [row[group+'_gt_motion_rms'] for row in trajectory], alpha=.2)
            ax.set(title=group+' GT short displacement RMS', xlabel='Recovery temporal progress', ylabel='rad' if group=='arms' else '0..1')
            ax.grid(alpha=.3)
        fig.suptitle(skill+' | GT only, no model inference'); fig.tight_layout()
        fig.savefig(args.output / f'{skill}_gt_inventory.png', dpi=140); plt.close(fig)
    (args.output / 'preflight.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != 'policies' and k != 'datasets'}, indent=2))
    print('Data inventory saved; CUDA available:', report['cuda_available'])


def load_offline_policy(config, denoising_steps=10):
    """Load a local inference policy; does not construct a network/robot server."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this execution environment')
    torch.set_num_threads(8)
    os.environ['QWEN25_PATH'] = '/media/data/jiayi/hf_model/Qwen2.5-VL-3B-Instruct'
    if str(MODEL) not in sys.path:
        sys.path.insert(0, str(MODEL))
    # Native reset resolves its robot config relative to this directory.
    os.chdir(MODEL)
    from deploy.lingbot_vla_policy import LingbotVLAServer
    policy = LingbotVLAServer(config['checkpoint'], robot_norm_path=config['norm'],
                             use_length=config['horizon'], num_denoising_step=denoising_steps,
                             use_compile=False)
    policy.reset(config['robot'])
    features = policy.vla.feature_transform.org_features
    if features['actions'] != ['action'] or features['states'] != ['observation.state']:
        raise ValueError('This evaluation requires original Kuavo 16D action/state layout')
    return policy


def open_offline_dataset(root, horizon=50):
    """Use the existing LeRobot loader and its native multi-camera alignment."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    root = Path(root).resolve()
    meta = LeRobotDatasetMetadata(root.name, root=root)
    dataset = LeRobotDataset(root.name, root=root,
                            delta_timestamps={'action': [i/meta.fps for i in range(horizon)]})
    records = meta.episodes
    if hasattr(records, 'to_list'): records = records.to_list()
    if hasattr(records, 'to_pandas'): records = records.to_pandas()
    if hasattr(records, 'to_dict'): records = records.to_dict('records')
    if isinstance(records, dict): records = list(records.values())
    return dataset, meta, records


def offline_observation(sample, features, prompt):
    """Build only current images/state/task. Future GT actions never enter inference."""
    import torch
    state = sample['observation.state'].cpu().numpy().copy()
    obs = {'observation.state': state, 'task': prompt}
    sha = hashlib.sha256(state.tobytes())
    for key in sorted(features['images']):
        image = (sample[key]*255).to(torch.uint8).permute(1,2,0).cpu().numpy()
        sha.update(key.encode()); sha.update(image.tobytes()); obs[key] = image
    return obs, sha.hexdigest()


def predict(args, config):
    import copy
    skill = args.skills[0]
    c = config['normal' if args.policy == 'normal' else skill]
    d = config[skill]; root = Path(d['dataset']); h = c['horizon']
    policy = load_offline_policy(c, args.denoising_steps)
    from deploy.lingbot_vla_policy import set_seed_everywhere
    features = policy.vla.feature_transform.org_features
    dataset, meta, records = open_offline_dataset(root, h)
    arrays = {k: [] for k in ('prediction', 'gt', 'state', 'episode', 'frame', 'progress', 'valid', 'seed', 'input_sha256')}
    for record in records:
        ep = int(record['episode_index'])
        if args.episodes and ep not in args.episodes: continue
        start, end = int(record['dataset_from_index']), int(record['dataset_to_index'])
        for i in np.unique(np.rint(np.linspace(0, end-start-1, args.points)).astype(int)):
            sample = dataset[start + int(i)]
            state = sample['observation.state'].cpu().numpy().copy(); gt = sample['action'].cpu().numpy().copy()
            obs, input_hash = offline_observation(sample, features, c['prompt'])
            for repeat in range(args.repeats):
                seed = args.seed + ep*100000 + int(i)*args.repeats + repeat
                set_seed_everywhere(seed)
                prediction = policy.infer(copy.deepcopy(obs))['action']
                if prediction.shape != (h,16): raise ValueError(f'Unexpected chunk {prediction.shape}')
                values = (prediction, gt, state, ep, i, i/max(1,end-start-1), min(h,end-start-i), seed, input_hash)
                for key,value in zip(arrays, values): arrays[key].append(value)
            print(f'{skill}/{args.policy}: episode={ep}, frame={i}, samples={len(arrays["frame"])}', flush=True)
    if not arrays['prediction']: raise ValueError('No selected episodes')
    np.savez_compressed(args.output / f'{skill}_{args.policy}.npz', **{k:np.asarray(v) for k,v in arrays.items()})
    (args.output / f'{skill}_{args.policy}_manifest.json').write_text(json.dumps(dict(policy=c, dataset=d['dataset'], arguments=vars(args) | {'output':str(args.output)}, physical_space='absolute joint targets rad; grippers 0..1; FeatureTransform.unapply already applied', robot_config_sha256=digest(MODEL/'configs/robot_configs'/f"{c['robot']}.yaml")), indent=2))


def analyze(args):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/action_agreement_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for skill in args.skills:
        n = np.load(args.output/f'{skill}_normal.npz', allow_pickle=False)
        r = np.load(args.output/f'{skill}_recovery.npz', allow_pickle=False)
        for key in ('episode','frame','seed','input_sha256','gt','state','valid','progress'):
            if not np.array_equal(n[key], r[key]): raise ValueError(f'Unpaired input: {skill}/{key}')
        rows = []
        for j in range(len(n['frame'])):
            row = {k: n[k][j].item() for k in ('episode','frame','progress','seed')}
            row.update(metrics(n['prediction'][j],r['prediction'][j],n['gt'][j],n['state'][j],int(n['valid'][j]),args.short,args.motion_epsilon)); rows.append(row)
        write_csv(args.output/f'{skill}_metrics.csv',rows)
        repeat_rows=[]
        for ep,frame in sorted(set(zip(n['episode'].tolist(), n['frame'].tolist()))):
            ids=np.flatnonzero((n['episode']==ep)&(n['frame']==frame))
            item=dict(episode=ep,frame=frame,progress=float(n['progress'][ids[0]]),repeats=len(ids))
            for group,dims in GROUPS.items():
                for label,data in [('normal',n),('recovery',r)]:
                    chunks=data['prediction'][ids][:,:,dims]
                    differences=[float(np.abs(chunks[a]-chunks[b]).mean()) for a in range(len(ids)) for b in range(a+1,len(ids))]
                    item[group+'_'+label+'_repeat_mae']=float(np.mean(differences)) if differences else float('nan')
            repeat_rows.append(item)
        write_csv(args.output/f'{skill}_repeat_variability.csv',repeat_rows)
        # Bin within episode first, so long trajectories and repeats do not dominate.
        binned=[]
        for b in range(10):
            selected=[x for x in rows if min(9,int(x['progress']*10))==b]
            if not selected: continue
            item={'progress': (b+.5)/10,'episodes':len(set(x['episode'] for x in selected))}
            for key in rows[0]:
                if key in ('episode','frame','progress','seed'): continue
                means=[]
                for ep in sorted(set(x['episode'] for x in selected)):
                    vals=np.asarray([x[key] for x in selected if x['episode']==ep]); vals=vals[np.isfinite(vals)]
                    if len(vals): means.append(vals.mean())
                item[key]=float(np.mean(means)) if means else float('nan')
                item[key+'_episode_sd']=float(np.std(means)) if means else float('nan')
            binned.append(item)
        write_csv(args.output/f'{skill}_progress_bins.csv',binned)
        panels=[('arms_nr_mae','Arm difference (rad)'),('left_nr_mae','Left difference (rad)'),('right_nr_mae','Right difference (rad)'),('grippers_nr_mae','Gripper difference (0..1)'),('arms_nr_direction_cos','Short direction cosine'),('arms_both_stationary','Both stationary fraction')]
        fig, axes=plt.subplots(3,2,figsize=(13,11))
        x=[b['progress'] for b in binned]
        for ax,(key,title) in zip(axes.flat,panels):
            ax.plot(x,[b[key] for b in binned], 'o-',label=key)
            if key=='arms_nr_mae':
                for k in ('arms_normal_gt_mae','arms_recovery_gt_mae'): ax.plot(x,[b[k] for b in binned],label=k)
            if key=='arms_both_stationary':
                for k in ('arms_normal_motion_rms','arms_recovery_motion_rms','arms_gt_motion_rms'): ax.plot(x,[b[k] for b in binned],label=k)
            ax.set(title=title,xlabel='Recovery temporal progress'); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.suptitle(skill+' | per-episode means | temporal progress is not completion evidence'); fig.tight_layout(); fig.savefig(args.output/f'{skill}_agreement.png',dpi=160); plt.close(fig)
        # Raw chunk examples at start/middle/end of the first sampled episode, first repeat.
        indices=np.flatnonzero(n['episode']==n['episode'][0]); indices=indices[[0,len(indices)//2,-1]]
        fig,axes=plt.subplots(16,3,figsize=(15,30),sharex=True)
        for col,j in enumerate(indices):
            for dim in range(16):
                ax=axes[dim,col]; ax.plot(n['prediction'][j,:,dim],label='Normal'); ax.plot(r['prediction'][j,:,dim],label='Recovery'); v=int(n['valid'][j]); ax.plot(np.arange(v),n['gt'][j,:v,dim],label='GT'); ax.axhline(n['state'][j,dim],color='gray',ls=':'); ax.set_ylabel(f'dim {dim}');
                if dim==0: ax.set_title(f"episode {n['episode'][j]}, progress {n['progress'][j]:.2f}"); ax.legend()
        fig.tight_layout(); fig.savefig(args.output/f'{skill}_chunks.png',dpi=110); plt.close(fig)
        print(skill, 'saved paired metrics and plots:',len(rows),'samples')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['preflight','predict','analyze','run'],default='preflight')
    p.add_argument('--skills',nargs='+',choices=['multi','right','front'],default=['multi','right','front'])
    p.add_argument('--policy',choices=['normal','recovery'],default='normal')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/action_agreement')
    p.add_argument('--episodes',type=int,nargs='+'); p.add_argument('--points',type=int,default=21)
    p.add_argument('--repeats',type=int,default=3); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--short',type=int,default=5); p.add_argument('--motion-epsilon',type=float,default=.01)
    p.add_argument('--denoising-steps',type=int,default=10)
    args=p.parse_args(); args.output=args.output.resolve(); args.output.mkdir(parents=True,exist_ok=True)
    if min(args.points,args.repeats,args.short,args.denoising_steps)<1 or args.motion_epsilon<0: p.error('invalid sampling/metric parameters')
    if args.stage=='analyze': analyze(args); return
    config=configuration()
    if len({c['horizon'] for c in config.values()})!=1: raise ValueError('Model chunk lengths differ')
    if args.stage=='preflight': preflight(args,config)
    elif args.stage=='predict':
        if len(args.skills)!=1: p.error('predict requires exactly one skill')
        predict(args,config)
    else:
        preflight(args,config)
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; preflight saved, inference not run')
        for skill in args.skills:
            for policy in ('normal','recovery'):
                cmd=[sys.executable,str(Path(__file__).resolve()),'--stage','predict','--skills',skill,'--policy',policy,'--output',str(args.output),'--points',str(args.points),'--repeats',str(args.repeats),'--seed',str(args.seed),'--denoising-steps',str(args.denoising_steps)]
                if args.episodes: cmd+=['--episodes',*map(str,args.episodes)]
                subprocess.run(cmd,check=True)
        analyze(args)

if __name__=='__main__': main()
