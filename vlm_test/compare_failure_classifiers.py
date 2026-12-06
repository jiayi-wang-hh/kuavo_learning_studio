"""Offline four-way vs three independent Y/N requests on frozen log images. No ROS/VLA."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen
from vlm_test.evaluate_multiskill_prompt import input_image
from vlm_test.qwen_service import RemoteQwenAdapter

LABELS = ['normal', 'front', 'multi', 'right']


def summarize(rows, mode):
    metrics = {}
    valid = [r for r in rows if r[mode]['prediction'] is not None]
    matrix = {a: {b: 0 for b in LABELS + ['invalid']} for a in LABELS}
    for r in rows:
        matrix[r['truth']][r[mode]['prediction'] or 'invalid'] += 1
    for label in LABELS:
        tp = sum(r['truth'] == label and r[mode]['prediction'] == label for r in rows)
        fp = sum(r['truth'] != label and r[mode]['prediction'] == label for r in rows)
        fn = sum(r['truth'] == label and r[mode]['prediction'] != label for r in rows)
        metrics[label] = dict(precision=tp/(tp+fp) if tp+fp else None,
                              recall=tp/(tp+fn) if tp+fn else None)
    return dict(n=len(rows), invalid=len(rows)-len(valid), confusion=matrix, per_class=metrics,
                accuracy=sum(r['truth']==r[mode]['prediction'] for r in rows)/len(rows) if rows else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('outputs/failure_case_ab_sample/manifest.json'))
    p.add_argument('--service-url',default='http://127.0.0.1:5560')
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--four-only',action='store_true')
    p.add_argument('--prompt',type=Path)
    args=p.parse_args()
    manifest=json.loads(args.manifest.read_text())
    prompt_path=args.prompt or Path(manifest['prompt'])
    prompt=json.loads(prompt_path.read_text())
    binary_path=Path(__file__).parent/'prompts/package_independent_binary_v1.json'
    binary_config=json.loads(binary_path.read_text())
    prompts={'four':prompt['skill_prompt'], **binary_config['prompts']}
    selected=[r for r in manifest['examples'] if r['truth'] in LABELS]
    prepared=[(r,input_image(r)) for r in selected]
    if args.check_only:
        print(json.dumps(dict(n=len(prepared),excluded=len(manifest['examples'])-len(prepared),
                              prompts=prompts,mode='no_model_no_network'),ensure_ascii=False,indent=2));return
    with urlopen(args.service_url+'/metadata',timeout=5) as response: metadata=json.load(response)
    adapter=RemoteQwenAdapter(args.service_url,metadata['model_path'],metadata['precision'])
    dest=args.manifest.parent/(time.strftime('run_%Y%m%dT%H%M%S',time.gmtime())+f'_{time.time_ns()%1_000_000_000:09d}Z')
    dest.mkdir(exist_ok=False)
    result=dict(metadata=metadata,manifest=manifest,prompt_path=str(prompt_path),prompt_sha256=hashlib.sha256(prompt_path.read_bytes()).hexdigest(),prompts=prompts,binary_version=binary_config['version'],rows=[],
                protocol='Both arms greedy, thinking off, WITHOUT vocabulary masking. Client requests max_new_tokens=1; existing service uses 24 when allowed_labels is absent. Frozen RGB; three Y/N requests sequential; offline exploratory sample, not held-out accuracy.')
    for index,(row,im) in enumerate(prepared):
        record=dict(id=row['id'],truth=row['truth'],image=row['image'],
                    image_sha256=hashlib.sha256(Path(row['image']).read_bytes()).hexdigest())
        # Alternate order to reduce systematic warm-up/load bias.
        for mode in (['four'] if args.four_only else (['four','binary'] if index%2==0 else ['binary','four'])):
            started=time.monotonic();answers={}
            for key in (['four'] if mode=='four' else ['front','multi','right']):
                try:
                    raw,timing=adapter.generate_raw(im,prompts[key],max_new_tokens=1)
                    answers[key]=dict(raw=raw,timing=timing)
                except Exception as exc: answers[key]=dict(raw=None,error=str(exc))
            if mode=='four':
                raw=answers['four']['raw'];prediction=raw.strip() if isinstance(raw,str) and raw.strip() in LABELS else None
            else:
                values={k:v['raw'].strip() if isinstance(v['raw'],str) else None for k,v in answers.items()}
                prediction=None if any(v not in ['Y','N'] for v in values.values()) else next((k for k in ['multi','front','right'] if values[k]=='Y'),'normal')
            record[mode]=dict(prediction=prediction,answers=answers,seconds=time.monotonic()-started)
        result['rows'].append(record)
        result['metrics']={m:summarize(result['rows'],m) for m in (['four'] if args.four_only else ['four','binary'])}
        (dest/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps(record,ensure_ascii=False),flush=True)
    print('Results:',dest/'results.json')


if __name__=='__main__': main()
