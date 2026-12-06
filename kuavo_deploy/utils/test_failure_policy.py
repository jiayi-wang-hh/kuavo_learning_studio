import unittest
from .failure_policy import classify,finish_attempt


def scene(labels,counts=None,stamps=(11.,12.,13.)):
    counts=counts or [1]*3
    return dict(fresh=True,recent_votes=[dict(skill=l,stamp_s=t,package_count=n) for l,t,n in zip(labels,stamps,counts)])


class PolicyTests(unittest.TestCase):
    def test_all_failures_use_two_of_three(self):
        for label in ['front','multi','right']:
            for labels in [[label,'normal',label],['normal',label,label],[label,label,'normal']]:
                self.assertEqual(classify(scene(labels,[2]*3)),label)

    def test_no_failure_majority_is_normal_not_unknown(self):
        for labels in [['front','right','multi'],['normal','normal','front'],['normal','right','front']]:
            self.assertEqual(classify(scene(labels,[2]*3)),'normal')

    def test_count_support_only_for_multi(self):
        self.assertEqual(classify(scene(['multi']*3,[1,2,1])),'normal')
        self.assertEqual(classify(scene(['right','normal','right'],[None]*3)),'right')
        self.assertIsNone(classify(scene(['multi']*3,[None]*3)))
        self.assertEqual(classify(scene(['multi']*3,[None]*3),use_count=False),'multi')

    def test_invalid_stale_old_and_repeated_frames_do_not_become_normal(self):
        s=scene(['normal']*3);s['fresh']=False;self.assertIsNone(classify(s))
        self.assertIsNone(classify(scene(['bad']*3)))
        for stamps in [(11,11,12),(11,10,12),(11,12,16),(9,11,12)]:
            self.assertIsNone(classify(scene(['normal']*3,stamps=stamps),boundary=10))
        s=scene(['normal']*3);s['recent_votes'].pop();self.assertIsNone(classify(s))

    def test_same_failure_retry_is_bounded_and_resets_after_resolution(self):
        retries={};finish_attempt('right','right',retries,1)
        with self.assertRaisesRegex(RuntimeError,'retry limit'):finish_attempt('right','right',retries,1)
        finish_attempt('right','multi',retries,1);self.assertNotIn('right',retries)
        finish_attempt('right','right',retries,1)
