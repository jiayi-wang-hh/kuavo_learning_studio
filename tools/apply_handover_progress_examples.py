#!/usr/bin/env python3
"""Apply user-provided P1 end frames to v4 candidates without editing source labels."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import annotate_handover_progress as ann

EXAMPLES = {0: 131, 1: 122, 2: 138, 8: 120, 7: 91, 14: 127, 15: 132,
            17: 113, 23: 73, 30: 99, 31: 89, 48: 86}
EXCLUDE_PROGRESS_TRAINING = (35, 37)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default=ann.DEFAULT_DATASET)
    p.add_argument('--input', default=None, help='Existing automatic candidates; omit to generate them in a temporary directory')
    p.add_argument('--output', default='outputs/handover_progress_five_phase_v5')
    args = p.parse_args()
    temp = tempfile.TemporaryDirectory(prefix='handover-progress-') if args.input is None else None
    if temp is not None:
        args.input = str(Path(temp.name) / 'candidates')
        subprocess.run([sys.executable, str(Path(__file__).with_name('auto_annotate_handover_five_phase.py')),
                        '--dataset', args.dataset, '--output', args.input], check=True)
    ann.LABELS = ('P0', 'P1', 'P2', 'P3', 'P4', 'Unknown')
    ann.LABEL_SCHEME = 'handover_five_phase_motion_v4'
    source = ann.Dataset(args.dataset, args.input)
    documents = {ep: source.get(ep) for ep in sorted(source.episodes)}
    ann.LABEL_SCHEME = 'handover_five_phase_motion_v5'
    dest = ann.Dataset(args.dataset, args.output)
    if any(dest.annotation_path(ep).exists() for ep in dest.episodes) or (dest.output / 'progress_training_manifest.json').exists():
        raise SystemExit('Output exists; refusing to overwrite')
    for ep, end in EXAMPLES.items():
        d = documents[ep]; events = d['auto_annotation']['events']
        rc, rr, lr = (events[k] for k in ('right_close_command', 'right_release_command', 'left_release_command'))
        if any(v is None for v in (rc, rr, lr)) or not 0 < rc <= end < rr < lr < d['length']:
            raise ValueError('Cannot reconcile supplied boundary with event ordering for episode %s' % ep)
        def seg(start, stop, label, note):
            return {'start': start, 'end': stop, 'label': label, 'note': note}
        d['segments'] = [seg(0, rc-1, 'P0', '夹爪命令自动候选'),
                         seg(rc, end, 'P1', '结束帧由用户提供'),
                         seg(end+1, rr-1, 'P2', '起始帧依据用户提供的 P1 结束帧'),
                         seg(rr, lr-1, 'P3', '夹爪命令自动候选'),
                         seg(lr, d['length']-1, 'P4', '夹爪命令自动候选')]
        d['auto_annotation']['original_automatic_flags'] = d['auto_annotation']['flags']
        d['auto_annotation']['flags'] = [flag for flag in d['auto_annotation']['flags'] if flag != 'missing_p2_motion_onset']
        d['auto_annotation']['user_p1_end_frame'] = end
        d['auto_annotation']['p2_boundary_source'] = 'user_supplied_p1_end'
    for ep, d in documents.items():
        d['label_scheme'] = ann.LABEL_SCHEME
        d['status'] = 'draft'
        d['progress_training_excluded'] = ep in EXCLUDE_PROGRESS_TRAINING
        d['notes'] = 'P1边界如由用户提供则按该帧；其余边界为自动候选。仅供复核。'
        if ep not in EXAMPLES:
            d['auto_annotation']['p2_boundary_source'] = 'automatic_v4'
        dest.save(ep, d)
    manifest = {'schema_version': 1, 'label_scheme': ann.LABEL_SCHEME,
                'purpose': 'progress-related training candidate selection; not a train/validation/test split',
                'dataset_identity': dest.identity, 'excluded_episode_indices': list(EXCLUDE_PROGRESS_TRAINING),
                'included_episode_indices': [ep for ep in sorted(dest.episodes) if ep not in EXCLUDE_PROGRESS_TRAINING],
                'user_supplied_p1_end_frames': {str(ep): end for ep, end in sorted(EXAMPLES.items())},
                'note': 'Exclusion applies only to progress-related training; source episodes and labels are retained. Labels are draft candidates.'}
    (dest.output / 'progress_training_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print('Saved %d episodes; excluded only from progress training: %s' % (len(documents), list(EXCLUDE_PROGRESS_TRAINING)))
    if temp is not None:
        temp.cleanup()


if __name__ == '__main__':
    main()
