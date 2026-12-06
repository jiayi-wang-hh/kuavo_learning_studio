import unittest
from .multi_confirmation import candidate,decide


def scene(pairs, stamps=(11.,12.,13.)):
    rows=[dict(skill=s,package_count=n,stamp_s=t) for (s,n),t in zip(pairs,stamps)]
    return dict(fresh=True,last=rows[-1],recent_votes=rows)


class MultiTests(unittest.TestCase):
    def test_candidate_stops_before_consensus(self):
        self.assertFalse(candidate(scene([('normal',1),('normal',1),('multi',1)])))
        self.assertFalse(candidate(scene([('multi',1),('normal',1),('multi',1)])))
        self.assertTrue(candidate(scene([('multi',2),('normal',1),('multi',2)])))
        self.assertFalse(candidate(scene([('normal',2)]*3)))
        self.assertFalse(candidate(scene([('normal',1)]*3)))
        self.assertFalse(candidate(scene([('right',2)]*3)))

    def test_two_of_three_dual_agreement_survives_one_normal(self):
        self.assertEqual(decide(scene([('multi',2),('normal',2),('multi',2)]),10.),'multi')

    def test_classifier_only_false_positive_does_not_confirm(self):
        self.assertEqual(decide(scene([('multi',1)]*3),10.),'normal')

    def test_count_only_false_positive_does_not_confirm(self):
        self.assertEqual(decide(scene([('normal',2)]*3),10.),'normal')

    def test_release_normal_requires_both_tasks(self):
        self.assertEqual(decide(scene([('normal',0),('normal',1),('normal',1)]),10.),'normal')
        self.assertEqual(decide(scene([('normal',1),('multi',1),('normal',1)]),10.),'normal')

    def test_invalid_counts_never_become_zero(self):
        for n in (None,True,'2',-1,7):
            self.assertIsNone(decide(scene([('multi',n)]*3),10.))

    def test_old_duplicate_gapped_reordered_frames_cannot_confirm(self):
        for stamps in ((9.,11.,12.),(11.,11.,12.),(11.,10.5,12.),(11.,12.,16.)):
            self.assertIsNone(decide(scene([('multi',2)]*3,stamps),10.))

    def test_stale_and_insufficient_input(self):
        s=scene([('multi',2)]*3);s['fresh']=False
        self.assertIsNone(decide(s,10.));self.assertFalse(candidate(s))
        self.assertIsNone(decide(scene([('multi',2)]*2),10.))

    def test_count_evidence_survives_real_fresh_vote_reader_and_reset(self):
        from .skill_demo import FreshVotes
        from .test_skill_demo import judgment
        votes=FreshVotes()
        for t,label in [(11.,'multi'),(12.,'normal'),(13.,'multi')]:
            row=judgment(label,t);row['package_count']=2
            votes.feed(row,t+.1,t+.1)
        self.assertEqual(decide(votes.snapshot(13.1,13.1),10.),'multi')
        votes.reset(14.)
        self.assertIsNone(decide(votes.snapshot(14.1,14.1),14.))

    def test_other_failure_resolves_candidate_without_count_or_open_gate(self):
        for label in ['front','right']:
            self.assertEqual(decide(scene([(label,None)]*3),10.),label)
        self.assertEqual(decide(scene([('front',1),('normal',1),('front',1)]),10.),'normal')

    def test_normal_classification_is_not_blocked_by_auxiliary_failure(self):
        self.assertEqual(decide(scene([('normal',None)]*3),10.),'normal')

    def test_actual_exit_logs_no_longer_remain_unresolved(self):
        import json
        from pathlib import Path
        root=Path(__file__).resolve().parents[2]/'vlm_test/fixtures/multi_confirmation'
        for path in sorted(root.glob('*.json')):
            with self.subTest(log=path.name):
                case=json.loads(path.read_text())
                decisions=[(row['wall_s'],decide(row['snapshot'],case['boundary'])) for row in case['votes']]
                first=next(((t,d) for t,d in decisions if d is not None),None)
                self.assertIsNotNone(first)
                self.assertEqual(first[1],case['expected'])
                self.assertLess(first[0]-case['boundary'],12.)
