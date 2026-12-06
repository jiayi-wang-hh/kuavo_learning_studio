"""One package-scene decision: any confirmed failure, otherwise normal; None is unavailable."""
import math


def classify(snapshot, boundary=float('-inf'), max_gap=2.5, use_count=True):
    if not snapshot.get('fresh'):return None
    rows=snapshot.get('recent_votes',[])[-3:]
    if len(rows)!=3:return None
    stamps=[r.get('stamp_s') for r in rows]
    if any(type(t) not in (int,float) or not math.isfinite(t) or t<=boundary for t in stamps):return None
    if any(not 0<b-a<=max_gap for a,b in zip(stamps,stamps[1:])):return None
    labels=[]
    for row in rows:
        label=row.get('skill')
        if label not in ('normal','front','multi','right'):return None
        if label=='multi' and use_count:
            n=row.get('package_count')
            if type(n) is not int or not 0<=n<=6:return None
            if n<2:label='normal'
        labels.append(label)
    return next((label for label in ('multi','front','right') if labels.count(label)>=2),'normal')


def finish_attempt(skill,next_skill,retries,limit):
    """Count consecutive completed attempts still showing the SAME failure."""
    if next_skill!=skill:
        retries.pop(skill,None)
        return
    retry=retries.get(skill,0)+1
    if retry>limit:raise RuntimeError(f'{skill} failure persists after completed attempts; retry limit {limit} reached')
    retries[skill]=retry
