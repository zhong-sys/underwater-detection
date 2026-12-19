"""Simulate controller death and intentional stop without touching a real queue/GPU."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location('watchdog_check', Path(__file__).with_name('sota_queue_watchdog.py'))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
assert w.decision({'status': 'running'}, True, True, False) == 'monitoring'
assert w.decision({'status': 'running'}, False, True, False) == 'waiting_for_surviving_stage'
assert w.decision({'status': 'running'}, False, False, False) == 'recover'
assert w.decision({'status': 'running'}, True, True, True) == 'stopped'
assert w.decision({'status': 'stopped_by_user'}, False, False, False) == 'stopped'
assert w.decision({'status': 'completed'}, False, False, False) == 'finished'
real_popen = w.subprocess.Popen
real_sleep = w.time.sleep
real_alive = w.alive
commands = []
for intentional_stop in (False, True):
    with tempfile.TemporaryDirectory() as tmp:
        w.R = Path(tmp)
        w.M = w.R / 'migration'
        w.M.mkdir()
        d = w.M / 'queue'
        d.mkdir()
        state = dict(status='running', queue_pid=999999999, completed_tests=['yolov8n'], completed=['yolov8n'],
            current=dict(experiment='yolov10n', kind='preflight', log='failure.log'))
        w.save(d / 'status.json', state)
        w.save(d / 'plan.json', dict(after_status=str(w.M / 'duo.json')))
        w.save(w.M / 'sota_urpc_latest.json', dict(directory=str(d)))
        if intentional_stop:
            (d / 'STOP').touch()
        def launch(command, **kwargs):
            commands.append(command)
            s = json.loads((d / 'status.json').read_text())
            assert s['completed_tests'] == ['yolov8n']
            assert '--skip-failed' in command and command[-2:] == ['0', '--skip-failed']
            s.update(status='completed', queue_pid=999999998)
            w.save(d / 'status.json', s)
            return SimpleNamespace(pid=999999998)
        w.subprocess.Popen = launch
        w.time.sleep = lambda seconds: None
        w.alive = lambda pid, fragment: False
        sys.argv = ['check', '--dataset', 'urpc']
        w.main()
        final = json.loads((w.M / 'sota_urpc_watchdog_status.json').read_text())
        assert final['status'] == ('stopped' if intentional_stop else 'finished')
        assert len(commands) == 1
w.subprocess.Popen = real_popen
w.time.sleep = real_sleep
w.alive = real_alive
print('WATCHDOG_RECOVERY_STOP_AND_NO_OVERLAP_PASSED')
