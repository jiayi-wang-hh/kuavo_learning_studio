"""Replay labelled RGB examples through an existing Qwen service. No ROS/VLA/control.

--check-only validates inputs without contacting the service or loading a model.
"""
import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def input_image(row):
    if 'image' in row:
        path=Path(row['image'])
        if not path.is_absolute(): path=ROOT/path
        with Image.open(path) as source: image=source.convert('RGB')
    else:
        result=subprocess.run(['ffmpeg','-v','error','-ss',str(row['video_time_s']),
            '-i',row['video'],'-frames:v','1','-f','image2pipe','-vcodec','png','-'],
            capture_output=True,timeout=30,check=True)
        with Image.open(BytesIO(result.stdout)) as source: image=source.convert('RGB')
    if image.width != 640:
        height=max(2,int(round(image.height*640/image.width/2))*2)
        image=image.resize((640,height),Image.Resampling.BICUBIC)
    return image


def metrics(rows):
    valid=[r for r in rows if r.get('prediction') is not None]
    tp=sum(r['truth']=='multi' and r['prediction']=='multi' for r in rows)
    fp=sum(r['truth']!='multi' and r.get('prediction')=='multi' for r in rows)
    fn=sum(r['truth']=='multi' and r.get('prediction')!='multi' for r in rows)
    return dict(n=len(rows),correct=sum(r['truth']==r.get('prediction') for r in rows),
                invalid=len(rows)-len(valid),multi_precision=tp/(tp+fp) if tp+fp else None,
                multi_recall=tp/(tp+fn) if tp+fn else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'vlm_test/fixtures/multi_grasp_regression.json')
    p.add_argument('--prompt',type=Path,default=ROOT/'vlm_test/prompts/package_three_recoveries_platform_relative_v7.json')
    p.add_argument('--service-url',default='http://127.0.0.1:5560')
    p.add_argument('--model-path',default='/media/data/jiayi/hf_model/Qwen3.5-9B')
    p.add_argument('--precision',choices=['nf4','bf16'],default='nf4')
    p.add_argument('--output-root',type=Path,default=ROOT/'outputs/multiskill_prompt_eval')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    manifest=json.loads(args.manifest.read_text())
    prompt=json.loads(args.prompt.read_text())
    from vlm_test.skill_labels import validate_labels
    labels=validate_labels(prompt['output_labels'])
    examples=manifest['examples']
    if any(r['truth'] not in labels for r in examples): raise ValueError('Invalid ground truth')
    prepared=[(r,input_image(r)) for r in examples]
    if args.check_only:
        print(json.dumps(dict(mode='inputs_only_no_service_no_model_no_ros',n=len(prepared),
            examples=[dict(id=r['id'],truth=r['truth'],rgb_size=list(im.size)) for r,im in prepared]),indent=2))
        return
    from vlm_test.qwen_service import RemoteQwenAdapter
    from vlm_test.passive_vlm_monitor import strict_skill
    adapter=RemoteQwenAdapter(args.service_url,args.model_path,args.precision)
    if not adapter.one_token_supported: raise RuntimeError('Restart qwen_service to use one-token protocol')
    dest=args.output_root/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    dest.mkdir(parents=True,exist_ok=False)
    result=dict(mode='offline_replay_never_current_robot_state',manifest=manifest,
                prompt=prompt,service_url=args.service_url,precision=args.precision,rows=[])
    for row,im in prepared:
        record=dict(id=row['id'],truth=row['truth'],prediction=None,raw=None)
        started=time.monotonic()
        try:
            raw,timing=adapter.generate_raw(im,prompt['skill_prompt'],max_new_tokens=1,allowed_labels=labels)
            record.update(raw=raw,timing=timing)
            record['prediction']=strict_skill(raw,labels)['skill']
        except Exception as exc:
            record['error']=f'{type(exc).__name__}: {exc}'
        record['request_seconds']=time.monotonic()-started
        result['rows'].append(record)
        result['metrics']=metrics(result['rows'])
        (dest/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps(record,ensure_ascii=False),flush=True)
    print('Results:',dest/'results.json')
    print(json.dumps(result['metrics']))


if __name__=='__main__': main()
