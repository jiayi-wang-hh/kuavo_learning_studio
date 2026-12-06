import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from vlm_test.skill_reload import replace_skill, request_reload, publish


class Children:
    def __init__(self,audit):self.audit=audit;self.items=[]
    def close(self):self.audit.closed.extend(item[0] for item in self.items)
    def check(self):pass


class ReloadTests(unittest.TestCase):
    def test_replaces_only_selected_server_and_archives_log(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);manifest=root/'current.json';publish(manifest,{'old':True})
            audit=SimpleNamespace(directory=root,closed=[]);children=Children(audit)
            others=[('normal_server',object(),None),('right_server',object(),None)]
            children.items=others+[('multi_server',object(),None)]
            (root/'multi_server.log').write_text('previous')
            started=[]
            def start(skill):
                started.append(skill);children.items.append((skill+'_server',object(),None))
            replace_skill('multi',manifest,children,start,lambda skill:True,threading.Event(),1.)
            self.assertEqual(audit.closed,['multi_server']);self.assertEqual(started,['multi'])
            self.assertEqual(children.items[:2],others)
            self.assertFalse(manifest.exists()) # Manager republishes only after metadata readiness.
            self.assertEqual(len(list(root.glob('multi_server.*.log'))),1)

    def test_active_demo_rejects_reload_before_shutdown(self):
        with TemporaryDirectory() as tmp:
            manifest=Path(tmp)/'current.json';publish(manifest,{'old':True})
            children=Children(SimpleNamespace(closed=[]))
            with manifest.with_suffix('.client.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError,'exit Demo'):
                    replace_skill('multi',manifest,children,None,None,threading.Event(),1.)
            self.assertTrue(manifest.exists());self.assertEqual(children.audit.closed,[])

    def test_old_manager_is_rejected_without_creating_request(self):
        with TemporaryDirectory() as tmp:
            manifest=Path(tmp)/'current.json';publish(manifest,{'token':'never-print'})
            with self.assertRaisesRegex(RuntimeError,'No process was killed'):
                request_reload(manifest,'multi',1.)
            self.assertEqual(len(list(Path(tmp).iterdir())),1)


if __name__=='__main__':unittest.main()
