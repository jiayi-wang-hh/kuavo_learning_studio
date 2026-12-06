"""Offline entry re-selection regression checks; no ROS or policy initialization."""
import unittest

from kuavo_deploy.utils.skill_demo import resolve_recovery_entry


class RecoveryReselectionTests(unittest.TestCase):
    def run_sequence(self, results):
        prepared, events = [], []
        replies = iter(results)

        def prepare(skill, deadline):
            prepared.append(skill)
            return next(replies)

        selected = resolve_recovery_entry('multi', prepare, lambda: 0., 60.,
                                          lambda *a, **kw: events.append(kw))
        return selected, prepared, events

    def test_changed_skill_is_prepared_before_return(self):
        selected, prepared, events = self.run_sequence(['right', 'front', 'front'])
        self.assertEqual(selected, 'front')
        self.assertEqual(prepared, ['multi', 'right', 'front'])
        self.assertEqual([e['requested_skill'] for e in events], ['right', 'front'])

    def test_normal_cancels_without_preparing_normal_as_recovery(self):
        selected, prepared, _ = self.run_sequence(['right', 'normal'])
        self.assertEqual(selected, 'normal')
        self.assertEqual(prepared, ['multi', 'right'])

    def test_matching_scene_does_not_reenter(self):
        self.assertEqual(self.run_sequence(['multi'])[:2], ('multi', ['multi']))

    def test_oscillation_is_bounded(self):
        now = [0.]
        prepared = []

        def prepare(skill, deadline):
            prepared.append(skill)
            now[0] += 1
            return 'right' if skill == 'multi' else 'multi'

        with self.assertRaises(TimeoutError):
            resolve_recovery_entry('multi', prepare, lambda: now[0], 3., lambda *a, **kw: None)
        self.assertEqual(prepared, ['multi', 'right', 'multi'])

    def test_feedback_and_motion_failures_still_propagate(self):
        def prepare(*args):
            raise RuntimeError('stale feedback')

        with self.assertRaisesRegex(RuntimeError, 'stale feedback'):
            resolve_recovery_entry('multi', prepare, lambda: 0., 60., lambda *a, **kw: None)

    def test_unknown_label_is_rejected(self):
        with self.assertRaises(ValueError):
            self.run_sequence(['unknown'])
