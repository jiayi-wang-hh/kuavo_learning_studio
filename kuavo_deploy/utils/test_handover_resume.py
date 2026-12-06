import unittest
from .handover_resume import holding_guard,candidates


class ResumeTests(unittest.TestCase):
    def test_holding_guard_never_opens_hand_and_rejects_lost_hold(self):
        guard=holding_guard(0.)
        state=[0.]*16;state[15]=.6;guard(state)
        state[15]=.1
        with self.assertRaisesRegex(RuntimeError,'lost closure'):guard(state)
        state[15]=.6;state[7]=.5
        with self.assertRaisesRegex(RuntimeError,'Left hand changed'):guard(state)

    def test_selects_start_of_left_motion_with_right_held(self):
        rows=[]
        for i in range(35):
            state=[0.]*16;action=[0.]*16
            state[15]=action[15]=.8 if i>=5 else 0.
            state[0]=max(0,i-10)*.025
            action[7]=.9 if i>=25 else 0.
            rows.append(dict(frame_index=i,episode_index=0,timestamp=i*.1,**{'observation.state':state,'action':action}))
        selected=candidates(rows)
        self.assertTrue(selected)
        self.assertTrue(all(12<=r['frame_index']<=15 for r in selected))
        self.assertTrue(all(r['action'][7]==0 and r['observation.state'][15]>=.25 for r in selected))
