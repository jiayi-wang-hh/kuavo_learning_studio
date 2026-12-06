import unittest
from .handover_entry import late_window, check_entry_grippers


def episode(command_close=20,feedback_close=25):
    rows=[]
    for i in range(40):
        state=[0.]*16;action=[0.]*16
        state[8]=i*.025
        state[15]=.8 if i>=feedback_close else 0.
        action[15]=1. if i>=command_close else 0.
        rows.append(dict(timestamp=i*.1,frame_index=i,episode_index=0,
                         **{'observation.state':state,'action':action}))
    return rows


class LateEntryTests(unittest.TestCase):
    def test_entry_allows_closed_left_but_requires_finite_feedback_and_open_right(self):
        state=[0.]*16;state[7]=.9
        check_entry_grippers(state,.15)
        self.assertEqual(state[7],.9)
        state[15]=.3
        with self.assertRaisesRegex(RuntimeError,'right hand open'):check_entry_grippers(state,.15)
        for index in (7,15):
            state=[0.]*16;state[index]=float('nan')
            with self.assertRaisesRegex(RuntimeError,'Invalid'):check_entry_grippers(state,.15)

    def test_late_window_precedes_command_even_when_feedback_lags(self):
        rows,bounds=late_window(episode())
        self.assertEqual(bounds['closing_frame'],20)
        self.assertTrue(rows)
        self.assertTrue(all(r['frame_index']<20 and r['action'][15]==0 and r['observation.state'][15]==0 for r in rows))
        self.assertTrue(all(.7<=r['approach_phase']<=.85 for r in rows))

    def test_feedback_earlier_than_command_is_also_boundary(self):
        rows,bounds=late_window(episode(feedback_close=18))
        self.assertEqual(bounds['closing_frame'],18)
        self.assertTrue(all(r['frame_index']<18 for r in rows))

    def test_closed_initial_or_nonfinite_action_rejected(self):
        for value in (.8,float('nan')):
            rows=episode();rows[0]['action'][15]=value
            with self.assertRaises(ValueError):late_window(rows)

    def test_no_close_rejected(self):
        with self.assertRaises(ValueError):late_window(episode(100,100))
