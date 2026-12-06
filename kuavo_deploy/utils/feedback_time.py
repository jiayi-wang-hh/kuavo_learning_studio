"""Validate captured source stamps against a clock sampled after the data read."""
import math


def validate_stamp(stamp, clock, max_age, context):
    now=clock()
    age=now-stamp if isinstance(stamp,(int,float)) else None
    if (age is None or not math.isfinite(stamp) or not math.isfinite(now) or stamp<=0
            or not -.05<=age<=max_age):
        raise RuntimeError(f'Stale/foreign-clock feedback: {context}, stamp={stamp}, '
                           f'ros_now={now}, age_seconds={age}, allowed_age=[-0.05,{max_age}]')
    return stamp


def latest_stamp(buffers, key, lock, clock, max_age):
    with lock:
        buf=buffers.get(key)
        stamp=float(buf['timestamp'][-1]) if buf and buf['timestamp'] else None
    return validate_stamp(stamp,clock,max_age,key)
