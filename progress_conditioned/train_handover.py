#!/usr/bin/env python3
"""Train LingBot-VLA with per-frame Handover phase text (no dataset mutation)."""
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
LINGBOT = ROOT / 'kuavo_model/external_models/lingbot-vla'
sys.path.insert(0, str(LINGBOT))

DATASET = Path('/media/data/training_data/task4_bottle_handover_lerobot_v3.0/lerobot')
ANNOTATIONS = ROOT / 'outputs/handover_progress_five_phase_v5'
SPLIT = ROOT / 'outputs/progress_monitor_baseline_v1/split.json'
PHASES = {
    'P0': 'Approach the bottle with the right hand.',
    'P1': 'Grasp the bottle with the right hand and lift it.',
    'P2': 'Move and turn the right hand to prepare the handover.',
    'P3': 'The left hand holds the bottle; move it toward the basket.',
    'P4': 'Release the bottle with the left hand.',
}


def phase_prompt(task, phase):
    return f'{task.strip()} Current stage {phase}: {PHASES[phase]}'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_labels(dataset=DATASET, annotations=ANNOTATIONS, split_path=SPLIT, subset='train'):
    dataset, annotations, split_path = map(Path, (dataset, annotations, split_path))
    split = json.loads(split_path.read_text())
    manifest = json.loads((annotations / 'progress_training_manifest.json').read_text())
    if split['label_scheme'] != manifest['label_scheme'] or split['dataset_identity'] != manifest['dataset_identity']:
        raise ValueError('Split, annotations, or dataset identity do not match')
    identity = split['dataset_identity']
    if sha256(dataset / 'meta/info.json') != identity['info_sha256']:
        raise ValueError('Dataset info hash mismatch')
    for name, expected in identity['episode_metadata_sha256'].items():
        if sha256(dataset / name) != expected:
            raise ValueError('Dataset episode metadata hash mismatch: ' + name)
    groups = split['episodes']
    sets = [set(groups[k]) for k in ('train', 'validation', 'test')]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('Episode split overlaps')
    excluded = set(manifest['excluded_episode_indices'])
    if set.union(*sets) & excluded or set.union(*sets) != set(manifest['included_episode_indices']):
        raise ValueError('Split does not match progress training manifest')
    if subset not in groups:
        raise ValueError('Unknown split: ' + subset)
    labels, counts = {}, Counter()
    for ep in groups[subset]:
        path = annotations / f'episode_{ep:06d}.json'
        if sha256(path) != split['annotation_hashes'][str(ep)]:
            raise ValueError('Annotation changed since split was created: ' + str(path))
        data = json.loads(path.read_text())
        if data['dataset_identity'] != identity or data['label_scheme'] != manifest['label_scheme'] or data['episode_index'] != ep:
            raise ValueError('Invalid annotation: ' + str(path))
        if data.get('progress_training_excluded'):
            raise ValueError('Excluded episode in split: ' + str(ep))
        phase_by_frame = [None] * data['length']
        previous = -1
        for seg in data['segments']:
            a, b, name = seg['start'], seg['end'], seg['label']
            if type(a) is not int or type(b) is not int or not 0 <= a <= b < len(phase_by_frame) or a <= previous:
                raise ValueError('Invalid or overlapping annotation segment: ' + str(path))
            if name not in PHASES and name != 'Unknown':
                raise ValueError('Unrecognized phase: ' + str(name))
            if name in PHASES:
                phase_by_frame[a:b+1] = [name] * (b-a+1)
                counts[name] += b-a+1
            previous = b
        labels[ep] = phase_by_frame
    return labels, counts


def train_dataset_factory(original):
    class PhaseDataset:
        def __init__(self, *args, **kwargs):
            dataset_path = Path(kwargs['repo_id']).resolve()
            if dataset_path != DATASET.resolve():
                raise ValueError('Unexpected training dataset: ' + str(dataset_path))
            labels, counts = load_labels(dataset=dataset_path)
            self.base = original(*args, **kwargs)
            raw = self.base.dataset.hf_dataset
            eps = raw['episode_index']
            frames = raw['frame_index']
            self.items = []
            for index, (ep, frame) in enumerate(zip(eps, frames)):
                ep, frame = int(ep), int(frame)
                if ep in labels and 0 <= frame < len(labels[ep]) and labels[ep][frame] is not None:
                    self.items.append((index, labels[ep][frame]))
            if len(self.items) != sum(counts.values()):
                raise ValueError('Data/annotation frame mismatch: %d vs %d' % (len(self.items), sum(counts.values())))
            if not self.items:
                raise ValueError('No train samples')
            tokenizer = kwargs['tokenizer']
            max_length = self.base.feature_transform.data_config.tokenizer_max_length
            tasks = list(self.base.dataset_meta.tasks.index)
            for task in tasks:
                for phase in PHASES:
                    text = '<bos>' + phase_prompt(task, phase) + '\n'
                    if len(tokenizer(text, add_special_tokens=True)['input_ids']) > max_length:
                        raise ValueError('Stage prompt exceeds tokenizer_max_length')
            print('Progress-conditioned training: %d samples; counts=%s; split=train' % (len(self.items), dict(counts)), flush=True)

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            source_index, phase = self.items[index]
            item = self.base.dataset[source_index]
            item['task'] = phase_prompt(item['task'], phase)
            # Current observation determines condition; original future action chunk remains intact.
            return self.base.feature_transform.apply(item)

    return PhaseDataset


def preflight():
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    all_counts = {}
    for name in ('train', 'validation', 'test'):
        labels, counts = load_labels(subset=name)
        all_counts[name] = {'episodes': len(labels), 'frames': sum(counts.values()), 'phases': dict(counts),
                            'unknown_or_unlabeled': sum(sum(x is None for x in a) for a in labels.values())}
    tokenizer = AutoTokenizer.from_pretrained('/media/data/jiayi/hf_model/Qwen2.5-VL-3B-Instruct', local_files_only=True)
    task_table = pq.read_table(DATASET / 'meta/tasks.parquet').to_pandas()
    prompts = {phase: phase_prompt(str(task_table.index[0]), phase) for phase in PHASES}
    lengths = {phase: len(tokenizer('<bos>' + text + '\n', add_special_tokens=True)['input_ids']) for phase, text in prompts.items()}
    if max(lengths.values()) > 72:
        raise ValueError('Stage prompt exceeds 72 tokens: ' + str(lengths))
    ckpt = Path('/media/data/jiayi/outputs/kuavo_lingbotvla/task4_bottle_handover_lora/vlm_action_bs16_ga1_vs8/checkpoints/global_step_39285/hf_ckpt')
    weights = json.loads((ckpt / 'model.safetensors.index.json').read_text())['weight_map']
    if any('lora_' in k or 'base_layer' in k for k in weights):
        raise ValueError('Expected merged normal checkpoint')
    for filename in set(weights.values()):
        if not (ckpt / filename).is_file():
            raise ValueError('Missing checkpoint shard: ' + filename)
    print(json.dumps({'splits': all_counts, 'token_lengths': lengths, 'prompts': prompts, 'checkpoint': str(ckpt)}, indent=2))


def main():
    if sys.argv[1:] == ['--preflight']:
        return preflight()
    # The upstream entrypoint imports VLADataset into module scope. Replace only
    # that reference for this dedicated launcher; normal training is unaffected.
    from tasks.vla import train_lingbotvla as train
    train.VLADataset = train_dataset_factory(train.VLADataset)
    train.main()


if __name__ == '__main__':
    main()
