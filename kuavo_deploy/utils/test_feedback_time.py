import unittest
from threading import Lock
from .feedback_time import latest_stamp, validate_stamp


class FeedbackTimeTests(unittest.TestCase):
    def test_clock_is_read_after_stamp_despite_delayed_buffer_access(self):
        now=[100.]
        class Buffers:
            def get(self,key):
                now[0]+=.06
                return {'timestamp':[now[0]]}
        stamp=latest_stamp(Buffers(),'joint_q',Lock(),lambda:now[0],.5)
        self.assertEqual(stamp,100.06)

    def test_real_future_old_missing_or_nan_still_rejected(self):
        for stamp in (100.054,99.49,None,float('nan')):
            with self.subTest(stamp=stamp),self.assertRaisesRegex(RuntimeError,'age_seconds='):
                validate_stamp(stamp,lambda:100.,.5,'joint_q')

    def test_no_age_threshold_changes(self):
        self.assertEqual(validate_stamp(99.6,lambda:100.,.5,'joint_q'),99.6)
        self.assertEqual(validate_stamp(100.04,lambda:100.,.5,'joint_q'),100.04)
