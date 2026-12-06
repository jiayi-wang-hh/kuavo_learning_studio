"""Load configured LingBot checkpoint servers once; no ROS or robot control."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import threading
import uuid
from kuavo_deploy.utils.skill_demo import ROOT, load_demo, root_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo-config', type=Path, default=ROOT / 'configs/deploy/lingbot_skill_demo.yaml')
    parser.add_argument('--recovery-entry-mode', choices=['anchor', 'bag_initial', 'visual_precontact', 'approach_center', 'current'], help='Override Demo entry mode; bag_initial disables Normal Progress Monitor')
    parser.add_argument('--gpu', help='Physical GPU IDs for configured VLA servers; default: vla_gpu in config')
    parser.add_argument('--reload', choices=['normal','front','multi','right'], help='Reload only this Skill in an existing compatible manager; exit Demo first')
    args = parser.parse_args()
    spec = load_demo(args.demo_config)
    if args.recovery_entry_mode:
        spec['recovery_entry_mode'] = args.recovery_entry_mode
        from kuavo_deploy.utils.bag_initial_entry import validate_baseline
        validate_baseline(spec)
    manifest = root_path(spec.get('skill_service_manifest') or 'outputs/skill_servers/current.json')
    if args.reload:
        from vlm_test.skill_reload import request_reload
        result=request_reload(manifest,args.reload,spec['startup_timeout']+30)
        print(f"{args.reload}: reloaded, execution_horizon={result['execution_horizon']}",flush=True)
        return
    manifest.parent.mkdir(parents=True, exist_ok=True)
    owner = manifest.with_suffix('.owner.lock').open('a')
    try:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('A checkpoint service is already running for this manifest')
    from kuavo_deploy.src.scripts.script_skill_demo import Audit, OwnedProcesses, SkillClients
    from kuavo_server.launch import build_serve_argv, load_config, wrap_with_env
    run = manifest.parent / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run.mkdir()
    audit = Audit(run)
    children = OwnedProcesses(audit)
    stop = threading.Event()
    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, lambda *_: stop.set())
    token, clients, published = uuid.uuid4().hex, None, False
    try:
        cfg = load_config(root_path(spec['server_config']))
        if spec.get('recovery_entry_mode') in ('bag_initial','visual_precontact','approach_center','current'):
            cfg['adapters'][spec['skill_profiles']['normal']]['args']['progress_monitor'] = False
        gpu = args.gpu if args.gpu is not None else str(spec['vla_gpu'])
        print(f'Loading Normal + three Recovery policies on GPU {gpu}. Logs: {run}', flush=True)
        from kuavo_deploy.utils.skill_startup import start_sequential
        import time
        clients = SkillClients(spec, token)
        def start_skill(skill):
            profile = spec['skill_profiles'][skill]
            cmd = build_serve_argv(profile, cfg, ['--api_token', token])
            cmd = wrap_with_env(cmd, cfg['adapters'][profile].get('env', {}))
            children.start(skill + '_server', cmd, dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
        def startup_event(event, **fields):
            audit.emit(event, **fields)
            print(f"{fields['skill']}: {event}", flush=True)
        if not start_sequential(spec['expected_servers'], start_skill, clients.ready,
                                children.check, stop, time.monotonic,
                                spec['startup_timeout'], startup_event):
            return
        # Only metadata requests above: never select_action or initialize a robot.
        from vlm_test.skill_reload import publish, replace_skill
        reload_directory=run/'reload'
        reload_directory.mkdir(mode=0o700)
        def publish_manifest():
            publish(manifest,dict(token=token,expected_servers=spec['expected_servers'],logs=str(run),gpu=gpu,
                                  reload_directory=str(reload_directory)))
        publish_manifest()
        published = True
        def reload_one(skill):
            nonlocal spec,cfg,clients
            new_spec=load_demo(args.demo_config)
            # A single reload cannot silently change other loaded servers.
            for other in spec['expected_servers']:
                if other!=skill and new_spec['expected_servers'][other]!=spec['expected_servers'][other]:
                    raise RuntimeError('Another Skill configuration changed; reload it separately first')
            new_cfg=load_config(root_path(new_spec['server_config']))
            new_spec['expected_servers']={**spec['expected_servers'],skill:new_spec['expected_servers'][skill]}
            if new_spec.get('recovery_entry_mode') in ('bag_initial','visual_precontact','approach_center','current'):
                new_cfg['adapters'][new_spec['skill_profiles']['normal']]['args']['progress_monitor']=False
            old_spec,old_cfg=spec,cfg
            probe=SkillClients(new_spec,token)
            try:
                # Config is used only by the replacement process and metadata probe.
                cfg=new_cfg
                replace_skill(skill,manifest,children,start_skill,probe.ready,stop,spec['startup_timeout'])
                clients.close();clients=probe;spec=new_spec
                publish_manifest()
                audit.emit('skill_reloaded',skill=skill,execution_horizon=spec['expected_servers'][skill]['execution_horizon'])
            except BaseException:
                cfg=old_cfg;spec=old_spec;probe.close()
                # A failed replacement must not trip the whole-group watchdog.
                failed=[item for item in children.items if item[0]==skill+'_server']
                if not manifest.exists() and failed:
                    subset=OwnedProcesses(audit);subset.items=failed;subset.close()
                    children.items=[item for item in children.items if item not in failed]
                raise
        def watch():
            try:
                while not stop.wait(.5):
                    children.check()
                    for request in sorted(reload_directory.glob('*.request.json')):
                        response=request.with_name(request.name.replace('.request.json','.response.json'))
                        try:
                            skill=json.loads(request.read_text())['skill']
                            if skill not in spec['expected_servers']:raise ValueError('Unknown Skill')
                            reload_one(skill)
                            publish(response,dict(ok=True,execution_horizon=spec['expected_servers'][skill]['execution_horizon']))
                        except Exception as exc:
                            publish(response,dict(ok=False,error=f'{type(exc).__name__}: {exc}'))
                            audit.emit('skill_reload_failed',error=f'{type(exc).__name__}: {exc}')
                        finally:request.unlink(missing_ok=True)
            except Exception as exc:
                print(f'Checkpoint service failed: {exc}', flush=True)
                stop.set()
        threading.Thread(target=watch, daemon=True).start()
        print('Skills ready. Enter=保持加载；q / quit / exit=关闭。现在可运行 eval.py。', flush=True)
        # Daemon input thread permits SIGTERM/child failure to exit even while waiting for input.
        def console():
            while not stop.is_set():
                try:
                    command = input('Skills [Enter=保持 / q=关闭]> ').strip().lower()
                except EOFError:
                    return  # Keep loaded until signal.
                if command in ['q', 'quit', 'exit']:
                    stop.set()
                    return
                print('全部 checkpoint 保持加载。', flush=True)
        threading.Thread(target=console, daemon=True).start()
        stop.wait()
    finally:
        if published:
            manifest.unlink(missing_ok=True)
        if clients is not None:
            clients.close()
        children.close()
        audit.file.close()
        owner.close()
    print('全部 checkpoint 服务已关闭。', flush=True)


if __name__ == '__main__':
    main()
