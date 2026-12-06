"""Small fail-closed controller lease for optional A2-gated passive inference."""
import json
import math
from pathlib import Path
import time


def read_activation(path=None, now=None):
    if path is None:
        return dict(enabled=True,generation=0,not_before_ros=0.,reason=None)
    try:
        row=json.loads(Path(path).read_text())
        if type(row['enabled']) is not bool or type(row['generation']) is not int or row['generation']<0:
            raise ValueError('invalid flag/generation')
        for key in ('not_before_ros','lease_expires_wall_s'):
            if type(row[key]) not in (int,float) or not math.isfinite(row[key]):
                raise ValueError('invalid clock')
        if row['not_before_ros']<0:
            raise ValueError('negative capture boundary')
        current=time.time() if now is None else now
        row['reason']='activation_lease_expired' if row['lease_expires_wall_s']<=current else (None if row['enabled'] else 'waiting_for_a2')
        row['enabled']=row['enabled'] and row['reason'] is None
        return row
    except (OSError,ValueError,KeyError,TypeError):
        return dict(enabled=False,generation=-1,not_before_ros=0.,reason='activation_unavailable')


def activation_rejection(gate, stamp=None, generation=None):
    if not gate['enabled']:
        return gate['reason'] or 'waiting_for_a2'
    if generation is not None and generation!=gate['generation']:
        return 'activation_generation_changed'
    if stamp is not None and stamp<gate['not_before_ros']:
        return 'frame_before_a2'
    return None


class ActivationLease:
    def __init__(self,path,lease_seconds=20.):
        self.path=Path(path)
        self.lease_seconds=lease_seconds
        self.last_write=float('-inf')
        self.row=dict(enabled=False,generation=0,not_before_ros=0.)

    def update(self,enabled,boundary,now,force=False):
        changed=enabled!=self.row['enabled'] or boundary!=self.row['not_before_ros']
        if changed:
            self.row.update(enabled=enabled,not_before_ros=boundary,generation=self.row['generation']+1)
        if changed or force or now-self.last_write>=1.:
            row=dict(self.row,lease_expires_wall_s=now+self.lease_seconds)
            temp=self.path.with_suffix('.tmp')
            temp.write_text(json.dumps(row,allow_nan=False))
            temp.replace(self.path)
            self.last_write=now
        return changed
