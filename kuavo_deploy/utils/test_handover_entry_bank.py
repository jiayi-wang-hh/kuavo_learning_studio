"""Offline first-grasp candidate tests; no ROS, models or robot interfaces."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import pyarrow as pa
import pyarrow.parquet as pq
from .handover_entry_bank import proposals


class BankTests(unittest.TestCase):
    def test_uses_command_boundary_real_frames_and_excludes_closed_initial_episode(self):
        with TemporaryDirectory() as d:
            root=Path(d);(root/'data').mkdir();records=[]
            for ep in range(11):
                for i in range(40):
                    v=[0.]*16;a=[0.]*16;v[8]=ep*.02+i*.025;v[9]=ep*.03;v[10]=ep*ep*.001
                    a[15]=1. if i>=20 else 0.;v[15]=.8 if i>=25 else 0.
                    if ep==10:v[15]=.8
                    records.append(dict(episode_index=ep,frame_index=i,timestamp=i*.1,**{'observation.state':v,'action':a}))
            pq.write_table(pa.Table.from_pylist(records),root/'data/sample.parquet')
            with patch('kuavo_deploy.utils.handover_entry_bank.fk_positions',side_effect=lambda u,q:([0.,0.,0.],[q[7],q[8],.2+q[9]])):
                bank=proposals(root,'unused')
            self.assertEqual(bank['episode_count'],10)
            self.assertEqual(len({r['episode'] for r in bank['frames']}),8)
            self.assertEqual([r['id'] for r in bank['frames']],list('ABCDEFGH'))
            self.assertTrue(any(not r['included'] and r['episode']==10 for r in bank['episodes']))
            for row in bank['frames']:
                self.assertLess(row['frame'],20)
                self.assertEqual(row['closing_frame'],20)
                self.assertTrue(.45<=row['approach_phase']<=.65)
                original=next(r for r in records if r['episode_index']==row['episode'] and r['frame_index']==row['frame'])
                self.assertEqual(row['target'],original['observation.state'][:7]+original['observation.state'][8:15])
            self.assertEqual(bank['status'],'pending_visual_review')


if __name__=='__main__':unittest.main()
