"""Count parcels in frozen RGB images using existing Qwen service. No ROS or control."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen
from vlm_test.evaluate_multiskill_prompt import input_image
from vlm_test.qwen_service import RemoteQwenAdapter


def metrics(rows):
    matrix={str(i):{str(j):0 for j in range(7)}|{'invalid':0} for i in range(7)}
    tp=fp=fn=0
    for r in rows:
        p=r['prediction'];t=r['count_truth']
        matrix[str(t)][str(p) if p is not None else 'invalid']+=1
        tp+=bool(t>=2 and p is not None and p>=2)
        fp+=bool(t<2 and p is not None and p>=2)
        fn+=bool(t>=2 and (p is None or p<2))
    return dict(n=len(rows),correct=sum(r['prediction']==r['count_truth'] for r in rows),
                invalid=sum(r['prediction'] is None for r in rows),count_confusion=matrix,
                multi_tp=tp,multi_fp=fp,multi_fn=fn,
                multi_precision=tp/(tp+fp) if tp+fp else None,
                multi_recall=tp/(tp+fn) if tp+fn else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('outputs/package_count_eval/manifest.json'))
    p.add_argument('--service-url',default='http://127.0.0.1:5560')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args();manifest=json.loads(args.manifest.read_text());prepared=[(r,input_image(r)) for r in manifest['examples']]
    if args.check_only:
        print(json.dumps(dict(n=len(prepared),counts=[r['count_truth'] for r,_ in prepared])));return
    with urlopen(args.service_url+'/metadata',timeout=5) as f: metadata=json.load(f)
    adapter=RemoteQwenAdapter(args.service_url,metadata['model_path'],metadata['precision'])
    dest=args.manifest.parent/(time.strftime('run_%Y%m%dT%H%M%S',time.gmtime())+f'_{time.time_ns()%1000000000:09d}Z');dest.mkdir()
    result=dict(metadata=metadata,manifest=manifest,variants={},protocol='Single frozen RGB, greedy, no vocabulary mask; client asks 1 token, service may allow24; preliminary visual count labels.')
    for name,prompt in manifest['prompts'].items():
        rows=[]
        for r,im in prepared:
            row=dict(id=r['id'],image=r['image'],count_truth=r['count_truth'],prediction=None)
            start=time.monotonic()
            try:
                raw,timing=adapter.generate_raw(im,prompt,max_new_tokens=1)
                row.update(raw=raw,timing=timing)
                if raw.strip() in [str(x) for x in range(7)]: row['prediction']=int(raw.strip())
            except Exception as exc:row['error']=str(exc)
            row['seconds']=time.monotonic()-start;rows.append(row)
            result['variants'][name]=dict(prompt=prompt,rows=rows,metrics=metrics(rows))
            (dest/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(name,json.dumps(metrics(rows)),flush=True)
    print('Results:',dest/'results.json')


if __name__=='__main__': main()
