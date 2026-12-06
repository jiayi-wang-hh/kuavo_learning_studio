"""Isolated counterexample: zero multi post-exit grace, no exit pose migration.

Production controller/config files are unchanged. Default is validation only.
Existing release, scene, settling, safety and entry checks remain enabled.
"""
import argparse
import json
from pathlib import Path
from kuavo_deploy.utils.skill_demo import ROOT, load_demo, validate_deployment


def experiment_spec(config):
    spec=load_demo(config)
    if spec.get('recovery_entry_mode')=='anchor':
        raise ValueError('This ablation requires a fixed entry mode; anchor exit alignment would remain active')
    # Production config intentionally requires a positive grace. This isolated
    # runtime override allows exactly zero without changing that validation.
    # Freeze this counterexample to its original four-way trigger; do not inherit
    # the newer dual-task confirmation experiment or its conflict timeout.
    spec['multi_confirmation']={'enabled':False}
    spec['failure_policy']={'enabled':False,'same_failure_retries':1}
    spec['multi_exit_delay_seconds']=0.0
    spec['multi_normal_handoff_reference']=''
    spec['multi_return_to_entry']=False
    spec['multi_return_to_bag_last']=False
    spec['multi_completion']={**spec.get('multi_completion',{}),'enabled':False}
    spec['ablation']='multi_direct_normal_no_grace_no_exit_pose'
    return spec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/deploy/deploy_lingbot_package.yaml')
    p.add_argument('--demo-config',type=Path,default=ROOT/'configs/deploy/lingbot_skill_demo.yaml')
    p.add_argument('--execute',action='store_true',help='Explicitly run the robot Demo')
    args=p.parse_args()
    spec=experiment_spec(args.demo_config)
    validate_deployment(args.config)
    if not args.execute:
        print(json.dumps({k:spec.get(k) for k in ['ablation','recovery_entry_mode','multi_exit_delay_seconds',
            'multi_normal_handoff_reference','multi_return_to_entry','multi_return_to_bag_last','multi_completion','multi_confirmation']},indent=2))
        return
    from kuavo_deploy.src.scripts.script_skill_demo import execute
    execute(args.config.resolve(),spec)


if __name__=='__main__':main()
