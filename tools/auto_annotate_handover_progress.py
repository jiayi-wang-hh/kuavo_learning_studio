#!/usr/bin/env python3
"""Generate draft Handover P0-P3 labels from robot state and gripper commands."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from annotate_handover_progress import Dataset, DEFAULT_DATASET


def sustained(mask, start, count):
    for i in range(max(0, start), len(mask) - count + 1):
        if all(mask[i:i + count]):
            return i
    return None


def infer(rows, movement_threshold=0.04, stable_frames=3):
    rows = sorted(rows, key=lambda r: int(r['frame_index']))
    if [int(r['frame_index']) for r in rows] != list(range(len(rows))):
        raise ValueError('Episode frame indices are not contiguous from zero')
    state = np.asarray([r['observation.state'] for r in rows], dtype=float)
    action = np.asarray([r['action'] for r in rows], dtype=float)
    if state.shape != (len(rows), 16) or action.shape != state.shape or not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError('Invalid state or action')
    n = len(rows)
    rc = sustained(action[:, 15] >= .5, 0, stable_frames)
    left_close = sustained(action[:, 7] >= .5, (rc + 1) if rc is not None else 0, stable_frames)
    right_feedback = sustained(state[:, 15] >= .25, rc if rc is not None else 0, stable_frames)
    right_release = sustained(action[:, 15] <= .15, left_close if left_close is not None else n, stable_frames)
    left_release = sustained(action[:, 7] <= .15, (left_close + stable_frames) if left_close is not None else n, stable_frames)
    onset = None
    # First sustained left-arm displacement after right-hand closing, relative to pre-grasp posture.
    if rc is not None and left_close is not None and left_close > rc:
        baseline = np.median(state[max(0, rc - 3):rc + 1, :7], axis=0)
        moving = np.max(np.abs(state[:, :7] - baseline), axis=1) >= movement_threshold
        onset = sustained(moving, rc + 1, stable_frames)
        if onset is not None and onset >= left_close:
            onset = None
    flags = []
    for event, value in [('right_close', rc), ('right_feedback', right_feedback), ('left_motion', onset), ('left_close', left_close), ('right_release', right_release), ('left_release', left_release)]:
        if value is None:
            flags.append('missing_' + event)
    # Do not fabricate a phase when the necessary boundary is missing.
    labels = ['Unknown'] * n
    if rc is not None:
        labels[:rc] = ['P0'] * rc
        if onset is not None:
            labels[rc:onset] = ['P1'] * (onset - rc)
            if left_release is not None and left_release > onset:
                labels[onset:left_release] = ['P2'] * (left_release - onset)
                labels[left_release:] = ['P3'] * (n - left_release)
            else:
                labels[onset:] = ['P2'] * (n - onset)
        else:
            # Only the right grasp interval before the first ambiguous handover evidence is P1.
            end = left_close if left_close is not None else n
            labels[rc:end] = ['P1'] * (end - rc)
    segments = []
    for i, label in enumerate(labels):
        if not segments or segments[-1]['label'] != label:
            segments.append({'start': i, 'end': i, 'label': label, 'note': '自动候选，需结合视频复核'})
        else:
            segments[-1]['end'] = i
    return segments, {'method': 'gripper_and_left_arm_v1', 'movement_threshold_rad': movement_threshold,
                      'stable_frames': stable_frames, 'right_close_command': rc,
                      'right_closed_feedback': right_feedback, 'left_arm_motion': onset,
                      'left_close_command': left_close, 'right_release_command': right_release,
                      'left_release_command': left_release, 'flags': flags,
                      'limitations': ['夹爪闭合和释放不证明持瓶或放入篮子', 'P2 起点根据左臂关节运动估计', 'P3 起点根据左夹爪释放估计，须视频复核']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default=DEFAULT_DATASET)
    p.add_argument('--output', default='outputs/handover_progress_auto_v2')
    p.add_argument('--movement-threshold', type=float, default=.04)
    p.add_argument('--stable-frames', type=int, default=3)
    args = p.parse_args()
    if args.movement_threshold <= 0 or args.stable_frames < 1:
        p.error('Threshold and stable frames must be positive')
    d = Dataset(args.dataset, args.output)
    existing = [str(d.annotation_path(ep)) for ep in d.episodes if d.annotation_path(ep).exists()]
    if existing:
        raise SystemExit('Refusing to overwrite existing annotations: ' + ', '.join(existing[:3]))
    groups = {}
    for path in sorted((d.root / 'data').glob('**/*.parquet')):
        for row in pq.read_table(path, columns=['episode_index', 'frame_index', 'observation.state', 'action']).to_pylist():
            groups.setdefault(int(row['episode_index']), []).append(row)
    generated = []
    for ep in sorted(d.episodes):
        rows = groups.get(ep, [])
        if len(rows) != int(d.episodes[ep]['length']):
            raise ValueError('Unexpected frame count for episode %s' % ep)
        segments, audit = infer(rows, args.movement_threshold, args.stable_frames)
        doc = d.get(ep)
        doc.update(annotator='automatic_candidate', status='draft', segments=segments,
                   notes='自动生成的候选，未核实物理持瓶与任务完成；请复核。', auto_annotation=audit)
        generated.append((ep, doc))
    for ep, doc in generated:
        d.save(ep, doc)
    print('Generated %d draft episode annotations in %s' % (len(generated), d.output))
    print('Episodes with missing event(s): %s' % [ep for ep, doc in generated if doc['auto_annotation']['flags']])


if __name__ == '__main__':
    main()
