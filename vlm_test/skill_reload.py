"""Single-policy replacement under the same lease used by Demo clients."""
import fcntl
import json
import os
import time
import uuid


def publish(path, payload):
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    fd=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as stream:json.dump(payload,stream)
    temporary.replace(path)


def replace_skill(skill, manifest, children, start, ready, stop, timeout):
    with manifest.with_suffix('.client.lock').open('a') as lease:
        try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Demo is using checkpoints; exit Demo before reload')
        manifest.unlink(missing_ok=True)  # No new client may attach to a partial group.
        name=skill+'_server'
        selected=[item for item in children.items if item[0]==name]
        if len(selected)!=1:raise RuntimeError('Expected exactly one owned server for '+skill)
        # Reuse the existing bounded process-group shutdown, restricted to this skill.
        subset=type(children)(children.audit)
        subset.items=selected
        subset.close()
        children.items=[item for item in children.items if item[0]!=name]
        log=children.audit.directory/(name+'.log')
        if log.exists():log.rename(log.with_name(name+'.'+uuid.uuid4().hex+'.log'))
        start(skill)
        deadline=time.monotonic()+timeout
        while not stop.is_set():
            if ready(skill):return
            # Other servers retain their processes and model memory.
            children.check()
            if time.monotonic()>deadline:raise TimeoutError('Reload readiness timeout for '+skill)
            stop.wait(.5)
        raise InterruptedError('Service stopped during reload')


def request_reload(manifest, skill, timeout):
    info=json.loads(manifest.read_text())
    directory=info.get('reload_directory')
    if not directory:raise RuntimeError('Running manager predates single-skill reload; one manager restart is required to enable it. No process was killed.')
    from pathlib import Path
    directory=Path(directory);identity=uuid.uuid4().hex
    request=directory/(identity+'.request.json');response=directory/(identity+'.response.json')
    publish(request,dict(skill=skill))
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if response.exists():
            result=json.loads(response.read_text());response.unlink()
            if not result.get('ok'):raise RuntimeError(result.get('error','Reload failed'))
            return result
        time.sleep(.5)
    raise TimeoutError('Reload request still pending; inspect checkpoint service logs before retrying')
