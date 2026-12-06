#!/usr/bin/env python3
"""Export Handover draft labels in the existing LingBot extractor's format."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import annotate_handover_progress as ann


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default=ann.DEFAULT_DATASET)
    p.add_argument('--annotations',default='outputs/handover_progress_five_phase_v5')
    p.add_argument('--split',default='outputs/progress_monitor_baseline_v1/split.json')
    p.add_argument('--output',default='outputs/handover_lingbot_labels_v1')
    a=p.parse_args();ann.LABEL_SCHEME='handover_five_phase_motion_v5';ann.LABELS=('P0','P1','P2','P3','P4','Unknown')
    d=ann.Dataset(a.dataset,a.annotations); spec=json.loads(Path(a.split).read_text())
    if spec['dataset_identity']!=d.identity or spec['label_scheme']!=ann.LABEL_SCHEME:raise ValueError('Split identity mismatch')
    groups={}
    for file in sorted((d.root/'data').glob('**/*.parquet')):
        for row in pq.read_table(file,columns=['episode_index','frame_index','timestamp','observation.state']).to_pylist():
            groups.setdefault(row['episode_index'],[]).append(row)
    out=Path(a.output)
    if out.exists() and any(out.iterdir()):raise ValueError('Output is not empty')
    (out/'episodes').mkdir(parents=True,exist_ok=True)
    classes=['P0','P1','P2','P3','P4'];seen=set()
    for src,dst in [('train','train'),('validation','val'),('test','test')]:
        episodes=spec['episodes'][src]
        if seen.intersection(episodes) or set(episodes).intersection(spec['excluded']):raise ValueError('Split overlap or excluded episode')
        seen.update(episodes)
        (out/(dst+'_episodes.txt')).write_text(''.join(str(ep)+'\n' for ep in episodes))
        for ep in episodes:
            doc=d.get(ep);r=sorted(groups[ep],key=lambda x:x['frame_index']);n=len(r)
            if n!=doc['length'] or [v['frame_index'] for v in r]!=list(range(n)):raise ValueError('Invalid frames')
            phase=np.full(n,-1,np.int8)
            for seg in doc['segments']:
                if seg['label'] in classes:phase[seg['start']:seg['end']+1]=classes.index(seg['label'])
            np.savez_compressed(out/'episodes'/('episode_%03d.npz'%ep),
                state=np.asarray([v['observation.state'] for v in r],np.float32),
                frame_index=np.asarray([v['frame_index'] for v in r],np.int32),
                timestamp=np.asarray([v['timestamp'] for v in r],np.float32),phase=phase,
                valid=phase>=0,overlap=np.zeros(n,dtype=bool),cycle=np.full(n,-1,np.int16),
                progress=np.full(n,np.nan,np.float32))
    (out/'provenance.json').write_text(json.dumps({'source_split':str(Path(a.split).resolve()),'scheme':ann.LABEL_SCHEME,'classes':classes,'labels_are_draft':True,'excluded':spec['excluded']},indent=2)+'\n')
    print('Exported',len(seen),'episodes to',out)

if __name__=='__main__':main()
