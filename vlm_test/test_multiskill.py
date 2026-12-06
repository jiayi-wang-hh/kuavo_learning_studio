"""Offline multi-skill protocol/routing regression tests; no ROS, GPU, model or SDK."""
import ast
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import yaml
from contextlib import nullcontext
from unittest.mock import patch

from PIL import Image
from vlm_test.skill_labels import SKILL_LABELS, one_token_ids
from vlm_test.passive_vlm_monitor import strict_skill, classify
from vlm_test.qwen_service import RemoteQwenAdapter
from vlm_test.test_passive_vlm_monitor import packet
from kuavo_deploy.utils.skill_demo import (FreshVotes, PostStopDecision, load_demo, ROOT,
    recovery_arm_index, recovery_completion_vote, RecoveryGripperCycle)
from kuavo_deploy.utils.test_skill_demo import judgment
import kuavo_deploy.utils.test_skill_demo as gate_tests


class MultiSkillTests(unittest.TestCase):
    def test_model_generation_enforces_one_token_and_label_whitelist(self):
        from recovery_harness.vlm import Qwen35SingleFrameAdapter
        captured = {}
        class Tensor:
            shape = (1, 5)
            def to(self, *args, **kwargs): return self
        class Tokens:
            shape = (1, 1)
        class Output:
            def __getitem__(self, key): return Tokens()
        class Model:
            def parameters(self): return iter([SimpleNamespace(device='cpu')])
            def generate(self, **kwargs):
                captured.update(kwargs)
                return Output()
        class Processor:
            tokenizer = SimpleNamespace(encode=lambda word, **kw: [SKILL_LABELS.index(word) + 10])
            def apply_chat_template(self, *a, **kw): return 'one current RGB'
            def __call__(self, **kw): return {'input_ids': Tensor()}
            def batch_decode(self, *a, **kw): return ['right']
        adapter = object.__new__(Qwen35SingleFrameAdapter)
        adapter.model, adapter.processor = Model(), Processor()
        adapter._torch = SimpleNamespace(inference_mode=nullcontext)
        adapter._synchronize_model_devices = lambda: None
        raw, timing = adapter.generate_raw(Image.new('RGB', (3,2)), 'test', allowed_labels=SKILL_LABELS)
        self.assertEqual(raw, 'right')
        self.assertEqual(captured['max_new_tokens'], 1)
        self.assertFalse(captured['do_sample'])
        self.assertEqual(captured['prefix_allowed_tokens_fn'](0,None), [10,11,12,13])
        self.assertEqual(timing['generated_tokens'], 1)

    def test_real_tokenizer_all_four_labels_are_single_and_unique(self):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file('/media/data/jiayi/hf_model/Qwen3.5-9B/tokenizer.json')
        ids = one_token_ids(tokenizer, SKILL_LABELS)
        self.assertEqual(len(set(ids)), 4)
        self.assertEqual([tokenizer.decode([i]) for i in ids], list(SKILL_LABELS))
        with self.assertRaises(ValueError):
            one_token_ids(tokenizer, ['normal', 'recovery'])

    def test_strict_one_word_contract_and_legacy_json_opt_in(self):
        for label in SKILL_LABELS:
            self.assertEqual(strict_skill(label, SKILL_LABELS), {'skill': label})
        for raw in ['recovery', ' normal', 'normal\n', 'front right', '{"skill":"right"}', '', 'unknown']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                strict_skill(raw, SKILL_LABELS)
        self.assertEqual(strict_skill('{"skill":"recovery"}'), {'skill': 'recovery'})

    def test_classifier_requests_one_token_and_records_same_input(self):
        class Adapter:
            def generate_raw(inner, image, prompt, **kwargs):
                self.assertEqual(kwargs['max_new_tokens'], 1)
                self.assertEqual(tuple(kwargs['allowed_labels']), SKILL_LABELS)
                kwargs['before_generate']()
                return 'right', {'generated_tokens': 1}
        image = Image.new('RGB', (848, 480), (10, 30, 90)); buffer = BytesIO()
        image.save(buffer, format='PNG')
        with TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'images').mkdir()
            row = classify(Adapter(), packet(data=buffer.getvalue()), 'test', root, 640,
                           lambda p: None, lambda: 100.2, SKILL_LABELS)
            self.assertEqual(row['parsed'], {'skill': 'right'})
            self.assertEqual(row['status'], 'parsed')
            with Image.open(row['input_image']) as saved:
                self.assertEqual(saved.size, (640, 362))

    def test_old_qwen_service_rejected_without_second_model_load(self):
        metadata = dict(model_path='/tmp/qwen', precision='nf4')
        with patch('vlm_test.qwen_service.urlopen', return_value=BytesIO(json.dumps(metadata).encode())) as rpc:
            client = RemoteQwenAdapter('http://127.0.0.1:5560', '/tmp/qwen', 'nf4')
            with self.assertRaisesRegex(RuntimeError, 'Restart qwen_service'):
                client.generate_raw(Image.new('RGB', (3, 2)), 'test', allowed_labels=SKILL_LABELS)
            self.assertEqual(rpc.call_count, 1)  # metadata only, no fallback/local loading

    def test_replay_metrics_never_treat_inference_error_as_normal(self):
        from vlm_test.evaluate_multiskill_prompt import metrics
        summary=metrics([dict(truth='normal',prediction='normal'),
                         dict(truth='multi',prediction=None),
                         dict(truth='normal',prediction='multi')])
        self.assertEqual(summary['correct'],1)
        self.assertEqual(summary['invalid'],1)
        self.assertEqual(summary['multi_recall'],0)
        self.assertEqual(summary['multi_precision'],0)

    def test_remote_request_carries_vocab_and_one_token_limit(self):
        metadata = dict(model_path='/tmp/qwen', precision='nf4', one_token_supported=True)
        replies = [BytesIO(json.dumps(metadata).encode()),
                   BytesIO(json.dumps(dict(raw='multi', timing={'generated_tokens': 1})).encode())]
        with patch('vlm_test.qwen_service.urlopen', side_effect=replies) as rpc:
            client = RemoteQwenAdapter('http://127.0.0.1:5560', '/tmp/qwen', 'nf4')
            raw, _ = client.generate_raw(Image.new('RGB', (3, 2)), 'test', allowed_labels=SKILL_LABELS)
            body = json.loads(rpc.call_args.args[0].data)
            self.assertEqual(body['max_new_tokens'], 1)
            self.assertEqual(body['allowed_labels'], list(SKILL_LABELS))
            self.assertEqual(raw, 'multi')

    def test_different_failures_never_accumulate_as_same_trigger(self):
        votes = FreshVotes(labels=SKILL_LABELS)
        for t, label in enumerate(['front', 'multi', 'right', 'right', 'right'], 100):
            votes.feed(judgment(label, t), t+.1, t+.1)
            expected = 1 if t <= 102 else t-101
            self.assertEqual(votes.snapshot(t+.1, t+.1)['streak'], expected)
        self.assertEqual(PostStopDecision(110, 3, 3).evaluate(votes.snapshot(104.1, 104.1), 104.1), 'right')
        votes.feed(judgment('recovery', 105), 105.1, 105.1)
        self.assertIsNone(votes.snapshot(105.1, 105.1)['last'])

    def test_routes_have_correct_ports_instructions_norms_and_hands(self):
        spec = load_demo(ROOT/'configs/deploy/lingbot_skill_demo.yaml')
        self.assertEqual(set(spec['expected_servers']), set(SKILL_LABELS))
        self.assertEqual([spec['expected_servers'][x]['port'] for x in SKILL_LABELS], [5557,5558,5559,5561])
        self.assertIn('global_step_39750', spec['expected_servers']['multi']['checkpoint'])
        self.assertIn('global_step_50000', spec['expected_servers']['right']['checkpoint'])
        self.assertIn('left area', spec['instructions']['multi'])
        self.assertIn('plattform', spec['instructions']['right'])  # preserve training text verbatim
        self.assertEqual([recovery_arm_index(spec,x) for x in SKILL_LABELS[1:]], [7,7,15])
        self.assertFalse(spec['recovery_skills']['front']['use_right_arm_entry'])
        self.assertFalse(spec['recovery_skills']['multi']['use_right_arm_entry'])
        self.assertFalse(spec['recovery_skills']['right']['use_right_arm_entry'])

    def test_bad_route_configuration_is_rejected_before_robot_imports(self):
        import copy
        base = yaml.safe_load((ROOT/'configs/deploy/lingbot_skill_demo.yaml').read_text())
        server = yaml.safe_load((ROOT/base['server_config']).read_text())
        for fault in ['duplicate_port', 'qwen_port', 'wrong_entry', 'legacy_prompt']:
            with self.subTest(fault=fault), TemporaryDirectory() as tmp:
                spec, profiles = copy.deepcopy(base), copy.deepcopy(server)
                if fault == 'duplicate_port':
                    profiles['adapters']['package_right']['args']['port'] = 5557
                elif fault == 'qwen_port':
                    profiles['adapters']['package_right']['args']['port'] = 5560
                elif fault == 'wrong_entry':
                    spec['recovery_skills']['multi']['use_right_arm_entry'] = True
                else:
                    spec['vlm_prompt'] = str(ROOT/'vlm_test/prompts/package_front_edge_tolerant_v4.json')
                server_path = Path(tmp)/'servers.yaml'
                server_path.write_text(yaml.safe_dump(profiles))
                spec['server_config'] = str(server_path)
                config_path = Path(tmp)/'demo.yaml'
                config_path.write_text(yaml.safe_dump(spec))
                with self.assertRaises(ValueError):
                    load_demo(config_path)

    def test_completion_can_handoff_but_not_interrupt_same_skill(self):
        def snapshot(label, streak=3):
            return dict(last={'skill':label}, fresh=True, streak=streak)
        self.assertFalse(recovery_completion_vote(snapshot('normal'), 'normal', 3,3))
        for active in SKILL_LABELS[1:]:
            self.assertFalse(recovery_completion_vote(snapshot(active), active, 3,3))
            self.assertFalse(recovery_completion_vote(snapshot('normal', 2), active, 3,3))
            self.assertTrue(recovery_completion_vote(snapshot('normal'), active, 3,3))
            other = next(x for x in SKILL_LABELS[1:] if x!=active)
            self.assertTrue(recovery_completion_vote(snapshot(other), active, 3,3))
        cycle = RecoveryGripperCycle(gate_tests.VoteTests.cycle_spec())
        self.assertEqual(cycle.update(0,0,0), 'waiting_for_grasp')
        self.assertEqual(cycle.update(.9,.4,.1), 'waiting_for_grasp')
        self.assertEqual(cycle.update(.9,.4,.41), 'grasp_observed')
        cycle.update(0,0,.5); cycle.update(0,0,.8)
        self.assertEqual(cycle.update(0,0,1.01), 'released')

    def test_real_client_dispatches_all_four_to_corresponding_servers(self):
        from kuavo_deploy.src.scripts.script_skill_demo import SkillClients
        spec = load_demo(ROOT/'configs/deploy/lingbot_skill_demo.yaml')
        created = {}
        class Client:
            def __init__(self, host, port, task_prompt):
                self.port, self.task_prompt = port, task_prompt
                self.policy = SimpleNamespace(api_token=None,
                    socket=SimpleNamespace(setsockopt=lambda *a:None, close=lambda **k:None),
                    context=SimpleNamespace(term=lambda:None))
                created[port] = self
            def select_action(self, obs):
                return (self.port, self.task_prompt, obs)
        with patch.dict('sys.modules', {'zmq':SimpleNamespace(LINGER=1,SNDTIMEO=2,RCVTIMEO=3),
                                       'kuavo_deploy.kuavo_service.client':SimpleNamespace(PolicyClient=Client)}):
            clients = SkillClients(spec, 'test-token')
            for label in SKILL_LABELS:
                port, prompt, observation = clients.action(label, {'test':'fresh-frame'})
                self.assertEqual(port, spec['expected_servers'][label]['port'])
                self.assertEqual(prompt, spec['instructions'][label])
                self.assertEqual(created[port].policy.api_token, 'test-token')
            clients.close()

    def test_imports_do_not_start_robot_or_models(self):
        for filename in ['vlm_test/skill_service.py','vlm_test/qwen_service.py',
                         'kuavo_deploy/src/scripts/script_skill_demo.py']:
            tree=ast.parse((ROOT/filename).read_text())
            for node in tree.body:
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, ['rospy','torch','kuavo_deploy.src.scripts.script'])


if __name__ == '__main__':
    unittest.main()
