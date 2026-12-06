#!/usr/bin/env python3
"""Produce five-phase draft annotations; FK and gripper events are proxies."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

import annotate_handover_progress as ann
from auto_annotate_handover_progress import sustained
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kuavo_deploy.utils.precontact_entry import fk_positions

ann.LABELS = ('P0', 'P1', 'P2', 'P3', 'P4', 'Unknown')
ann.LABEL_SCHEME = 'handover_five_phase_motion_v4'
URDF = json.loads(Path('configs/deploy/handover_terminal_poses.json').read_text())['urdf']


def infer(rows):
    rows = sorted(rows, key=lambda r: int(r['frame_index']))
    if [int(r['frame_index']) for r in rows] != list(range(len(rows))):
        raise ValueError('Invalid frame indices')
    s = np.asarray([r['observation.state'] for r in rows], float)
    a = np.asarray([r['action'] for r in rows], float)
    n = len(rows)
    if s.shape != (n, 16) or a.shape != s.shape or not np.isfinite(s).all() or not np.isfinite(a).all():
        raise ValueError('Invalid state/action')
    rc = sustained(a[:, 15] >= .5, 0, 3)
    held = sustained((a[:, 15] >= .5) & (s[:, 15] >= .25), rc or 0, 3)
    lc = sustained(a[:, 7] >= .5, (rc + 1) if rc is not None else n, 3)
    rr = sustained(a[:, 15] <= .15, lc if lc is not None else n, 3)
    lr = sustained(a[:, 7] <= .15, (rr + 3) if rr is not None else n, 3)
    # Right EE origin motion, not bottle position or calibrated fingertip TCP.
    p2 = None; metrics = None
    if held is not None and lc is not None and lc > held + 10:
        xyz = np.asarray([fk_positions(URDF, np.r_[v[:7], v[8:15]])[1] for v in s[held:lc+1]])
        fk_origin_z = fk_positions(URDF, np.r_[s[rc, :7], s[rc, 8:15]])[1][2]
        window = 10
        # Require both a substantial lift since closure and a sustained lateral
        # transport trend. The candidate is the fifth consecutive qualifying
        # frame, avoiding labeling the start of a look-ahead window as P2.
        qualifying = []
        for i in range(len(xyz) - window):
            d = xyz[i+window] - xyz[i]
            horizontal = float(np.linalg.norm(d[:2])); vertical = float(abs(d[2]))
            lift = float(xyz[i, 2] - fk_origin_z)
            qualifying.append(lift >= .09 and horizontal >= .04)
        start = sustained(qualifying, 0, 5)
        if start is not None:
            i = start + 4
            d = xyz[i+window] - xyz[i]
            p2 = held + i
            metrics = {'window_frames': window, 'horizontal_m': float(np.linalg.norm(d[:2])),
                       'vertical_m': float(abs(d[2])), 'lift_since_close_m': float(xyz[i, 2] - fk_origin_z),
                       'wrist_joint_delta_rad_l2': float(np.linalg.norm(s[p2+window, 12:15] - s[p2, 12:15])),
                       'qualifying_frames': 5, 'lift_threshold_m': .09, 'horizontal_threshold_m': .04}

    events = {'right_close_command': rc, 'right_held_proxy': held, 'p2_motion_onset': p2,
              'left_close_command': lc, 'right_release_command': rr, 'left_release_command': lr}
    missing = [k for k, v in events.items() if v is None]
    labels = ['Unknown'] * n
    if rc is not None:
        labels[:rc] = ['P0'] * rc
        if p2 is not None and p2 > rc:
            labels[rc:p2] = ['P1'] * (p2-rc)
            if rr is not None and rr > p2:
                labels[p2:rr] = ['P2'] * (rr-p2)
                if lr is not None and lr > rr:
                    labels[rr:lr] = ['P3'] * (lr-rr)
                    labels[lr:] = ['P4'] * (n-lr)
                else:
                    labels[rr:] = ['P3'] * (n-rr)
            elif lc is not None and lc > p2:
                labels[p2:lc] = ['P2'] * (lc-p2)
        else:
            # Without a reliable P2 boundary, do not mark the entire interval as P1.
            end = held if held is not None else rc
            labels[rc:end] = ['P1'] * (end-rc)
            if rr is not None:
                end3 = lr if lr is not None and lr > rr else n
                labels[rr:end3] = ['P3'] * (end3-rr)
                if end3 < n:
                    labels[end3:] = ['P4'] * (n-end3)
    segments = []
    for i, label in enumerate(labels):
        if not segments or segments[-1]['label'] != label:
            segments.append({'start': i, 'end': i, 'label': label, 'note': '自动候选；边界与持瓶状态待复核'})
        else:
            segments[-1]['end'] = i
    return segments, {'method': 'five_phase_fk_gripper_v2', 'events': events, 'p2_motion_window': metrics,
                      'flags': ['missing_' + x for x in missing], 'urdf': URDF,
                      'limitations': ['FK 为末端坐标系原点，不是瓶子或指尖位置', '命令闭合/松开不证明持瓶/交接成功', 'P2 为阈值估计，需画面复核']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default=ann.DEFAULT_DATASET)
    p.add_argument('--output', default='outputs/handover_progress_auto_five_phase_v4')
    args=p.parse_args(); d=ann.Dataset(args.dataset,args.output)
    if any(d.annotation_path(ep).exists() for ep in d.episodes):
        raise SystemExit('Output already contains annotations; refusing to overwrite')
    groups={}
    for path in sorted((d.root/'data').glob('**/*.parquet')):
        for row in pq.read_table(path,columns=['episode_index','frame_index','observation.state','action']).to_pylist():
            groups.setdefault(int(row['episode_index']),[]).append(row)
    docs=[]
    for ep in sorted(d.episodes):
        rows=groups.get(ep,[])
        if len(rows)!=int(d.episodes[ep]['length']): raise ValueError('Unexpected length for episode %s'%ep)
        segments,audit=infer(rows);doc=d.get(ep)
        doc.update(annotator='automatic_candidate',status='draft',segments=segments,
                   notes='P0–P4 自动候选，未确认实际抓握和交接；须复核。',auto_annotation=audit)
        docs.append((ep,doc))
        print('episode',ep,[(s['label'],s['start'],s['end']) for s in segments],flush=True)
    for ep,doc in docs:d.save(ep,doc)
    print('Saved',len(docs),'draft episodes to',d.output)
    print('Missing event episodes:',[ep for ep,doc in docs if doc['auto_annotation']['flags']])

if __name__=='__main__':main()
