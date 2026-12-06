import unittest
from types import SimpleNamespace
from .skill_startup import start_sequential


class StartupTests(unittest.TestCase):
    def run_start(self, fail=False, cancel=False):
        calls=[];seconds=[0.];stopped=[False];polls={}
        def launch(skill):calls.append(('start',skill))
        def ready(skill):
            polls[skill]=polls.get(skill,0)+1
            return not fail and polls[skill]>=2
        def emit(event,**kw):calls.append((event,kw['skill']))
        def wait(dt):
            seconds[0]+=dt
            if cancel:stopped[0]=True
        stop=SimpleNamespace(is_set=lambda:stopped[0],wait=wait)
        result=start_sequential(['normal','front','multi','right'],launch,ready,lambda:None,
                                stop,lambda:seconds[0],.5,emit)
        return result,calls

    def test_next_model_starts_only_after_previous_ready(self):
        result,calls=self.run_start()
        self.assertTrue(result)
        self.assertEqual(calls,[(event,skill) for skill in ['normal','front','multi','right']
                              for event in ['server_loading','start','server_ready']])

    def test_timeout_does_not_launch_later_models(self):
        with self.assertRaisesRegex(TimeoutError,'normal'):self.run_start(fail=True)

    def test_cancellation_does_not_launch_later_models(self):
        result,calls=self.run_start(cancel=True)
        self.assertFalse(result)
        self.assertEqual(calls,[('server_loading','normal'),('start','normal')])
