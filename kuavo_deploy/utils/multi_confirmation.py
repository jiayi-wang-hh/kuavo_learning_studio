"""Dual-evidence multi confirmation from distinct fresh post-stop frames."""
import math


def candidate(scene):
    # Count is supporting evidence, not an independent Skill trigger: counting
    # parcels near the board must not interrupt an otherwise normal transfer.
    if not scene.get('fresh'):return False
    rows=scene.get('recent_votes',[])[-3:]
    if len(rows)!=3:return False
    stamps=[r.get('stamp_s') for r in rows]
    if any(type(t) not in (int,float) or not math.isfinite(t) for t in stamps):return False
    if any(not 0<b-a<=2.5 for a,b in zip(stamps,stamps[1:])):return False
    return sum(r.get('skill')=='multi' and type(r.get('package_count')) is int
               and 2<=r['package_count']<=6 for r in rows)>=2


def decide(scene,boundary,max_gap=2.5):
    if not scene.get('fresh'): return None
    rows=scene.get('recent_votes',[])[-3:]
    if len(rows)!=3:return None
    stamps=[r.get('stamp_s') for r in rows]
    if any(type(t) not in (float,int) or not math.isfinite(t) or t<=boundary for t in stamps):return None
    if any(not 0<b-a<=max_gap for a,b in zip(stamps,stamps[1:])):return None
    labels=[r.get('skill') for r in rows]
    if any(label not in ('normal','front','multi','right') for label in labels):return None
    # A different stable class resolves the multi candidate; it does not need
    # open hands or successful count inference. Only entering multi needs both.
    for label in ('normal','front','right'):
        if labels==[label]*3:return label
    counts=[r.get('package_count') for r in rows]
    if any(type(n) is not int or not 0<=n<=6 for n in counts):return None
    if sum(r.get('skill')=='multi' and n>=2 for r,n in zip(rows,counts))>=2:return 'multi'
    return 'normal'  # Valid negative evidence: user requests binary multi / non-multi.
