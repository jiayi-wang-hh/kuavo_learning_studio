"""Offline handover configuration, protocol and completion checks; no robot/services."""
import json
from pathlib import Path
import unittest
import yaml
from kuavo_deploy.utils.skill_demo import ROOT, load_demo, RecoveryGripperCycle, recovery_exit_ready, recovery_trigger
from vlm_test.passive_vlm_monitor import strict_skill
from vlm_test.skill_labels import one_token_ids


class HandoverTests(unittest.TestCase):
    def test_right_entry_release_rejects_invalid_or_package_configuration(self):
        import tempfile
        base=yaml.safe_load((ROOT/'configs/deploy/lingbot_handover_demo.yaml').read_text())
        for key,value in [('enabled','yes'),('timeout',0.),('stable_seconds',6.),('open_threshold',.2),('arm_drift_tolerance',float('nan'))]:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as tmp:
                data=json.loads(json.dumps(base));data['handover_entry_release'][key]=value
                path=Path(tmp)/'demo.yaml';path.write_text(yaml.safe_dump(data))
                with self.assertRaises(ValueError):load_demo(path)
        package=yaml.safe_load((ROOT/'configs/deploy/lingbot_skill_demo.yaml').read_text())
        package['handover_entry_release']=base['handover_entry_release']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'demo.yaml';path.write_text(yaml.safe_dump(package))
            with self.assertRaisesRegex(ValueError,'handover'):load_demo(path)

    def test_independent_profiles_ports_manifest_and_exact_training_prompts(self):
        s=load_demo(ROOT/'configs/deploy/lingbot_handover_demo.yaml')
        p=load_demo(ROOT/'configs/deploy/lingbot_skill_demo.yaml')
        self.assertEqual(set(s['expected_servers']),{'normal','fallen'})
        self.assertEqual(s['recovery_skills']['fallen']['arm'],'right')
        self.assertEqual(s['recovery_completion'],{'fallen':'held'})
        self.assertTrue(s['preserve_eef_on_switch'])
        self.assertFalse(s['pre_recovery_release']['enabled'])
        self.assertTrue(s['handover_entry_release']['enabled'])
        self.assertEqual(s['handover_entry_release']['stable_seconds'],.5)
        self.assertFalse(p['handover_entry_release']['enabled'])
        self.assertNotEqual(s['skill_service_manifest'],p['skill_service_manifest'])
        self.assertNotEqual(s['qwen_service_url'],p['qwen_service_url'])
        self.assertFalse({v['port'] for v in s['expected_servers'].values()} & {v['port'] for v in p['expected_servers'].values()})
        deploy=yaml.safe_load((ROOT/'configs/deploy/deploy_lingbot_handover.yaml').read_text())
        self.assertEqual(deploy['inference']['go_bag_path'],'/home/kuavo/yuanmeng/start_bag/bottle_handover_start_1.bag')
        self.assertEqual(deploy['skill_demo_config'],'configs/deploy/lingbot_handover_demo.yaml')

    def test_dynamic_entry_keeps_current_runtime_references(self):
        fixed=load_demo(ROOT/'configs/deploy/lingbot_handover_demo.yaml')
        self.assertEqual(fixed['recovery_entry_mode'],'visual_precontact')
        bank=json.loads(Path(fixed['precontact_entry']['banks']['fallen']).read_text())
        self.assertEqual(set(fixed['precontact_entry']['banks']),{'fallen'})
        self.assertEqual(bank['operating_arm'],'right')
        self.assertEqual(bank['schema'],3)
        self.assertEqual(bank['sampling']['count'],5)
        self.assertEqual(bank['episode_count'],30)
        self.assertEqual(bank['total_selected'],577)
        self.assertTrue(fixed['recovery_policy_handoff']['enabled'])
        self.assertTrue(fixed['precontact_entry']['require_visual_review'])
        checkpoint=Path(fixed['expected_servers']['fallen']['checkpoint'])
        provenance=json.loads((checkpoint/'merge_provenance.json').read_text())
        self.assertEqual(provenance['epoch'],60)
        self.assertEqual(provenance['global_step'],24060)
        self.assertEqual(provenance['finite_bf16_tensor_count_verified'],1555)
        for path in (fixed['held_terminal_pose']['reference'],fixed['handover_normal_resume_reference'],
                     fixed['precontact_entry']['camera_file'],bank['review_file']):
            path=Path(path);self.assertTrue((path if path.is_absolute() else ROOT/path).is_file())
        self.assertEqual(fixed['instructions']['fallen'],
                         'Drag the lying down bottle to the right position and pick it up with right hand.')

    def test_binary_single_token_contract(self):
        from tokenizers import Tokenizer
        t=Tokenizer.from_file('/media/data/jiayi/hf_model/Qwen3.5-9B/tokenizer.json')
        self.assertEqual(len(one_token_ids(t,['normal','fallen'])),2)
        for word in ['normal','fallen']:self.assertEqual(strict_skill(word,['normal','fallen']),{'skill':word})
        for bad in ['recovery','fallen\n','{"skill":"fallen"}','right']:
            with self.assertRaises(ValueError):strict_skill(bad,['normal','fallen'])

    def test_fallen_two_of_three_distinct_fresh_frames(self):
        import itertools
        for words in itertools.product(('normal','fallen'),repeat=3):
            vote=dict(fresh=True,last={'skill':words[-1]},streak=1,
                      recent_votes=[dict(skill=k,stamp_s=i) for i,k in enumerate(words)])
            self.assertEqual(recovery_trigger(vote),'fallen' if words.count('fallen')>=2 else None)
            self.assertIsNone(recovery_trigger(dict(vote,fresh=False)))
        vote=dict(fresh=True,last={'skill':'fallen'},streak=3,
                  recent_votes=[dict(skill='fallen',stamp_s=1.)]*3)
        self.assertIsNone(recovery_trigger(vote))

    def test_held_completion_needs_grasp_feedback_and_fresh_normal(self):
        s=load_demo(ROOT/'configs/deploy/lingbot_handover_demo.yaml')
        from kuavo_deploy.utils.handover_completion import RegraspCycle, load_terminal
        cycle=RegraspCycle(s)
        vote=dict(fresh=True,last={'skill':'normal'},streak=3)
        data=load_terminal(str(ROOT/s['held_terminal_pose']['reference']))
        state=[0.]*16;state[8:15]=data['references'][0]['right_q'];state[15]=.8
        self.assertFalse(recovery_exit_ready(cycle,.8,vote,'fallen',s,state))
        cycle.stage='grasp_observed';cycle.holding_valid=True;cycle.confirmed_grasps=1
        self.assertFalse(recovery_exit_ready(cycle,.8,vote,'fallen',s,state))
        cycle.confirmed_grasps=2;cycle.completed_cycles=1
        self.assertTrue(recovery_exit_ready(cycle,.8,vote,'fallen',s,state))
        self.assertFalse(recovery_exit_ready(cycle,.8,vote,'fallen',s,[0.]*16))
        self.assertFalse(recovery_exit_ready(cycle,.8,vote,'fallen',s))
        self.assertFalse(recovery_exit_ready(cycle,0.,vote,'fallen',s,state))
        self.assertFalse(recovery_exit_ready(cycle,.8,dict(vote,fresh=False),'fallen',s,state))
        self.assertTrue(recovery_exit_ready(cycle,.8,dict(vote,last={'skill':'fallen'}),'fallen',s,state))
        visual=dict(fresh=True,last={'skill':'fallen'},streak=3,recent_votes=[dict(stamp_s=i,handover_ready=True) for i in range(3)])
        self.assertTrue(recovery_exit_ready(cycle,.8,visual,'fallen',s,[0.]*16))
        visual['recent_votes'][0]['handover_ready']=False
        self.assertFalse(recovery_exit_ready(cycle,.8,visual,'fallen',s,[0.]*16))
        self.assertIsNone(recovery_trigger(dict(fresh=True,last={'skill':'fallen'},streak=2),3))

if __name__=='__main__':unittest.main()
